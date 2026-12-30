#include "api.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/model_sampling.hpp"
#include "strix/serve/request_fields.hpp"
#include "native_memory.hpp"
#include "session_engine.hpp"
#include "cohort_decoder.hpp"
#include "cohort_slots.hpp"
#include "strix/serve/cohort_session.hpp"
#include "gemma4/features/features.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <set>
#include <thread>

namespace strix::gemma4::engine {
namespace {
using Json = strix::serve::Json;
using strix::serve::HttpRequest;
using strix::serve::HttpResponseWriter;
const Json& get(const Json& j, const char* name) {
    static const Json empty;
    const auto* p = j.find(name); return p ? *p : empty;
}
std::uint64_t integer(const Json& j, const char* field, std::uint64_t maximum = UINT32_MAX) {
    return strix::serve::unsigned_integer(j,field,maximum);
}
std::size_t env_count(const char* name, std::size_t fallback, std::size_t maximum) {
    return std::min(strix::env_number<std::size_t>(name, fallback), maximum);
}
bool serve_batched() { return strix::env_flag_default_on("STRIX_G4_SERVE_BATCH"); }
}
std::size_t serve_slots(std::size_t requested, bool single_pass) {
    if (!serve_batched()) return 1;
    const auto maximum = single_pass ? kDecodePassRows : coordinator_slots();
    return std::clamp<std::size_t>(
        requested != 0 ? requested : env_count("STRIX_G4_SERVE_SLOTS", kDecodePassRows, maximum), 1U, maximum);
}
ServePrefixPolicy serve_prefix_policy() {
    ServePrefixPolicy policy;
    policy.enabled = serve_batched() && strix::env_flag_default_on("STRIX_G4_SERVE_PREFIX");
    policy.max_bytes = std::uint64_t{env_count("STRIX_G4_SERVE_PREFIX_MB", 4096, 1U << 20U)} << 20U;
    return policy;
}
std::size_t cohort_serve_slots(std::size_t requested) {
    constexpr std::size_t maximum = Gemma4CohortDecoder::kPassRows;
    if (requested > maximum) throw std::invalid_argument("cohort --slots exceeds the decode pass capacity");
    const auto width = requested ? requested :
        strix::env_number<std::size_t>("STRIX_G4_SERVE_SLOTS", kDecodePassRows, 1U, maximum);
    return serve_batched() ? width : 1U;
}
std::size_t serve_slots(std::size_t requested, const Backend& backend, bool has_drafts) {
    // Packed serving and input continuation are limited to one physical pass.
    const bool single_pass = backend.uses_packed_serve() || (!has_drafts && backend.input_continuation_supported());
    return serve_slots(requested, single_pass);
}
std::string legacy_serve_route_notice(const Backend& backend, std::size_t slots) {
    if (backend.uses_packed_serve()) return {};
    const auto id = backend.identity();
    const auto* kind = id.find("backend");
    const std::string_view name =
        kind && kind->is_string() ? std::string_view(kind->as_string()) : std::string_view{};
    if (name != "gfx1151-device" && !name.ends_with("-device")) return {};
    return "strix-gemma4-serve: HIP " + std::string(name) + " uses legacy SessionEngine/Coordinator (" +
           std::to_string(slots) +
           " slots; packed serve path is CUDA-only because CohortSlots bypasses DevicePrefill many-row prefill, "
           "prefix/turn cache, thinking_budget, and per-request decode_bands; use strix-serve --serve-route cohort "
           "or STRIX_G4_SERVE_COHORT=1 for the HIP cohort route)";
}
ChatRequest parse_chat_request(const Json& j, DraftMode default_mode, const Request& defaults) {
    if (!j.is_object()) throw std::invalid_argument("chat request must be an object");
    for (const auto& [key,value] : j.as_object()) {
        (void)value;
        bool known = false;
        for (const auto* name : {"model","messages","tools","tool_choice","stream","stream_options","max_tokens",
                "max_completion_tokens","temperature","top_p","top_k","min_p","seed","enable_thinking","preserve_thinking",
                "conversational_mode","thinking_budget","chat_template_kwargs","dflash","n"}) known |= key == name;
        known |= strix::serve::is_presentation_field(key);
        if (!known) throw std::invalid_argument("unsupported field: "+key);
    }
    ChatRequest r;
    r.generation = defaults;
    r.generation.dflash = default_mode;
    auto messages = Json(get(j,"messages").as_array());
    // Deep-copy modified message/function objects; Json containers share storage.
    for (auto& m : messages.as_array()) {
        m = Json(m.as_object());
        if (const auto* calls = m.find("tool_calls")) {
            auto converted = Json(calls->as_array());
            for (auto& call : converted.as_array()) {
                call = Json(call.as_object());
                auto fn = Json(get(call,"function").as_object());
                if (get(fn,"arguments").is_string()) fn.set("arguments",strix::serve::parse_json_unique(get(fn,"arguments").as_string()));
                call.set("function",fn);
            }
            m.set("tool_calls",converted);
        }
    }
    Json kwargs = get(j,"chat_template_kwargs").is_null() ? Json::object() : Json(get(j,"chat_template_kwargs").as_object());
    for (const auto* name : {"enable_thinking","preserve_thinking","conversational_mode"}) if (j.find(name)) {
        if (kwargs.find(name)) throw std::invalid_argument(std::string("duplicate template option: ")+name);
        (void)get(j,name).as_bool(); kwargs.set(name,get(j,name));
    }
    r.input = gemma4::serve::chat_input(messages,kwargs);
    if (j.find("tools")) r.input.tools = get(j,"tools");
    if (j.find("tool_choice")) {
        const auto& choice = get(j,"tool_choice").as_string();
        if (choice == "none") r.input.tools = Json();
        else if (choice != "auto") throw std::invalid_argument("unsupported tool_choice");
    }
    if (j.find("n") && integer(get(j,"n"),"n") != 1) throw std::invalid_argument("n must be 1");
    if (j.find("stream")) (void)get(j,"stream").as_bool();
    if (j.find("stream_options")) {
        for (const auto& [key,value] : get(j,"stream_options").as_object())
            if (key != "include_usage" || !value.is_bool()) throw std::invalid_argument("unsupported stream_options");
    }
    if (j.find("max_tokens") && j.find("max_completion_tokens")) throw std::invalid_argument("choose one max token field");
    for (const auto* name : {"max_tokens","max_completion_tokens"}) if (j.find(name)) r.generation.max_tokens = integer(get(j,name),name);
    if (!r.generation.max_tokens) throw std::invalid_argument("max_tokens must be positive");
    const auto supplied = [&](const char* key) { return !get(j,key).is_null(); };
    auto& sampling = r.generation.sampling;
    strix::serve::SamplingParameters values;
    values.top_p = supplied("top_p") ? get(j,"top_p").as_double() : sampling.top_p;
    values.min_p = supplied("min_p") ? get(j,"min_p").as_double() : sampling.min_p;
    values.top_k = supplied("top_k") ? std::uint32_t(integer(get(j,"top_k"),"top_k")) : sampling.top_k;
    values.seed = supplied("seed") ? integer(get(j,"seed"),"seed",UINT64_MAX) : sampling.seed;
    values.temperature = supplied("temperature") ? get(j,"temperature").as_double() : sampling.temperature;
    const auto narrowed = sampling_from_request(values,sampling.draws);
    const bool infer = !supplied("temperature") &&
        !strix::serve::serial_temperature_override(sampling.policy(),sampling.explicit_temperature);
    sampling.top_k = narrowed.top_k; sampling.top_p = narrowed.top_p;
    sampling.min_p = narrowed.min_p; sampling.seed = narrowed.seed;
    sampling.temperature = infer ? omitted_token_sampling_temperature(sampling.top_k,sampling.top_p,sampling.min_p)
                                 : narrowed.temperature;
    sampling.explicit_temperature |= supplied("temperature");
    sampling.validate();
    if (j.find("thinking_budget")) r.thinking_budget = std::uint32_t(integer(get(j,"thinking_budget"),"thinking_budget"));
    if (r.thinking_budget && (!r.input.enable_thinking || r.thinking_budget >= r.generation.max_tokens))
        throw std::invalid_argument("thinking_budget requires thinking and must be below max_tokens");
    if (j.find("dflash")) {
        const auto& mode = get(j,"dflash").as_string();
        if (mode != "on" && mode != "off" && mode != "auto") throw std::invalid_argument("dflash must be on/off/auto");
        r.generation.dflash = mode == "on" ? DraftMode::on : mode == "off" ? DraftMode::off : DraftMode::automatic;
    }
    return r;
}
struct Api::Impl {
    struct Task final : strix::serve::GenerationContext {
        ChatRequest request;
        ChatResult result;
        Result packed_result;
        ChatSink sink;
        std::unique_ptr<ChatJob> chat;
        Request phase;
        std::optional<gemma4::serve::PreparedPrompt> prepared;
        session::KvHandle handle;
        std::uint64_t admitted=0, steps=0, width_sum=0, width_max=0, shared_prefill=0;
        bool prompt_kept=false, ended=false, allow_skeleton=false;
        bool skeleton_safe() const noexcept override { return allow_skeleton; }
        std::optional<TurnCacheRequest> turn;
        std::atomic<bool> cancelled{false};
        Cancelled client_gone;
        std::shared_ptr<strix::serve::GenerationOutput> output = std::make_shared<strix::serve::GenerationOutput>();
    };
    Backend& backend;
    gemma4::serve::Adapter adapter;
    DraftFactory drafts;
    DraftMode mode;
    Request defaults;
    TurnCacheConfig turn_config;
    bool turns=false;
    std::string model;
    strix::serve::GenerationQueue queue;
    strix::serve::DeploymentCallbacks deployment;
    std::shared_ptr<CostModel> costs = std::make_shared<CostModel>();
    std::mutex backend_mutex;
    std::unique_ptr<features::Exporter> feature_exporter;
    std::unique_ptr<strix::serve::ApiService> frontend;
    // STRIX_G4_SERVE_BATCH=0: one chat job at a time (queue.run + run_chat). Otherwise up to STRIX_G4_SERVE_SLOTS
    // (default 8) jobs share one Coordinator and decode together; STRIX_G4_SERVE_PREFILL_PER_STEP (default 1, 0 = all)
    // bounds the prompt chunks one step may prefill. Each job's ids equal the job run alone.
    const bool batched = serve_batched();
    const std::size_t slots;
    const std::size_t prefill_per_step = env_count("STRIX_G4_SERVE_PREFILL_PER_STEP",1,8);
    // Prompt rows per prefill chunk while other requests decode (0 = whole 512-row chunks).
    const std::size_t prefill_rows = env_count("STRIX_G4_SERVE_PREFILL_ROWS",64,512);
    // Prompt prefix cache (STRIX_G4_SERVE_PREFIX=0 off): committed states at the end of each prompt and of each
    // finished request, reused by a later prompt that starts with exactly those tokens (a conversation's next turn).
    // LRU within STRIX_G4_SERVE_PREFIX_MB (default 4096) of KV and 16 entries.
    const ServePrefixPolicy prefix_policy = serve_prefix_policy();
    const bool prefix_cache = batched && prefix_policy.enabled;
    const std::size_t prefix_bytes = static_cast<std::size_t>(prefix_policy.max_bytes);
    std::uint64_t steps=0;
    // An optional field this server does not know is ignored with one warning per name (the other engines' shared
    // API layer ignores them); STRIX_G4_SERVE_STRICT_FIELDS=1 restores the refusal. Fields that change sampling or
    // output (refuse_unexecuted) are refused either way.
    const bool strict_fields = strix::env_flag_default_off("STRIX_G4_SERVE_STRICT_FIELDS");
    std::mutex warned_mutex;
    std::set<std::string> warned_fields;
    void warn_ignored_field(const std::string& key) {
        {
            std::lock_guard lock(warned_mutex);
            if(!warned_fields.insert(key).second) return;
        }
        std::fprintf(stderr,"strix-gemma4-serve: ignoring unknown request field \"%s\" (STRIX_G4_SERVE_STRICT_FIELDS=1 refuses it)\n",key.c_str());
    }
    std::unique_ptr<SessionEngine> session_engine;
    std::unique_ptr<strix::serve::SessionRuntime> session_runtime;
    std::unique_ptr<CohortSlots> packed_slots;
    std::unique_ptr<strix::serve::CohortBackend> packed_backend;
    std::unique_ptr<strix::serve::CohortSession> packed;
    std::thread worker;
    strix::serve::SessionRuntime& runtime() { return packed ? packed->runtime() : *session_runtime; }

    void configure_packed() {
        using namespace strix::serve;
        if (turn_config.policy.enabled)
            throw std::invalid_argument("Gemma4 CUDA cohort requires turn-cache off");

        CohortConfig config;
        if (drafts) {
            auto decoder = std::make_unique<Gemma4CohortDecoder>(backend, drafts, defaults.draft_k);
            config = cohort_config(backend, *decoder);
            packed_backend = std::make_unique<Gemma4Cohort>(std::move(decoder), backend.config().max_positions,
                Gemma4CohortDecoder::kFrameRows, static_cast<std::uint32_t>(slots));
        } else {
            packed_slots = std::make_unique<CohortSlots>(backend, &backend_mutex);
            auto plain = std::make_unique<PackedSlotCohort<CohortSlots>>(*packed_slots,
                static_cast<std::uint32_t>(slots), CohortSlots::max_rows, backend.config().max_positions);
            plain->set_prompt_passes({.emits_first = false});
            packed_backend = std::move(plain);
            config.prompt_slice = CohortSlots::max_rows;
            config.context_draft = false;
            config.max_draft = 0;
            config.forward_prompts = true;
        }
        config.prompt_group = PrefillGroupPolicy::from_env([](const char* name) {
            const auto* value = strix::envcfg::text(name);
            return std::string(value ? value : "");
        });
        config.burst_admission = config.prompt_group.groups();

        CohortSessionHooks hooks;
        hooks.validate = [this](const GenerationJob& job) {
            (void)task(job);
            const auto vocab = backend.config().vocab;
            if (job.prompt.empty() || std::ranges::any_of(job.prompt, [vocab](auto id) { return id >= vocab; }))
                throw std::invalid_argument("invalid Gemma4 prompt token IDs");
        };
        if (drafts) {
            hooks.prepare = [](const GenerationJob& job, CohortRequest& request) {
                request.traits = cohort_traits(job.prompt, job.max_tokens, job.sampling.temperature > 0.0,
                    task(job)->request.generation.dflash);
            };
        }
        hooks.annotate = [this](const GenerationJob& job, const CohortResult& result, GenerationStats& stats) {
            if (!result.error.empty() || !job.output) return;
            auto t = task(job);
            auto& phase = t->packed_result;
            phase.ids = result.ids;
            phase.status = result.cancelled ? Status::cancelled : stats.finish == "stop" ? Status::stopped : Status::length;
            (void)t->chat->absorb(phase);
            auto receipt = Json::object();
            receipt.set("schedule", packed_slots ? "packed-slot" : "fixed-kv-mtp");
            receipt.set("steps", std::uint64_t(result.steps));
            receipt.set("drafted", result.drafted);
            receipt.set("accepted", result.accepted);
            (void)t->chat->end_phase(phase, receipt);
            t->result = t->chat->take();
            t->ended = true;
            t->output->parsed = gemma4::serve::shared_output(t->result.output);
            auto ids = Json::array(), phases = Json::array();
            for (auto id : result.ids) ids.push(std::uint64_t(id));
            for (const auto& item : t->result.receipts) phases.push(item);
            t->output->receipt = Json(Json::Object{{"generated_ids", ids}, {"phases", phases},
                                                  {"budget_continued", false}});
            if (t->result.finish == "tool_calls") stats.finish = "tool_calls";
        };
        packed = std::make_unique<CohortSession>(queue, *packed_backend, config, std::move(hooks));
    }
    static std::shared_ptr<Task> task(const strix::serve::GenerationJob& j) {
        auto t=std::dynamic_pointer_cast<Task>(j.family_context);
        if(!t || !t->chat) throw std::invalid_argument("Gemma4 requires typed chat context");
        return t;
    }
    Json phase_receipt(const Task& t) const {
        auto r=session_engine->lane_receipt(t.handle);
        if(batched) r.set("serve_batch",Json(Json::Object{{"mode","continuous"},{"slots",std::uint64_t(slots)},
            {"prefill_per_step",std::uint64_t(prefill_per_step)},{"prefill_rows",std::uint64_t(prefill_rows)},
            {"slot",std::uint64_t(t.handle.slot)},{"admitted_at_step",t.admitted},{"steps",t.steps},
            {"max_batch",t.width_max},{"mean_batch",t.steps?double(t.width_sum)/double(t.steps):0.0},
            {"steps_sharing_prefill",t.shared_prefill}}));
        if(prefix_cache || turns) {const auto c=session_runtime->cache_stats();
            r.set("serve_prefix",Json(Json::Object{{"cached_tokens",session_engine->result(t.handle).cached_tokens},
                {"entries",c.entries},{"bytes",c.bytes},{"hits",c.hits},{"misses",c.misses}}));}
        return r;
    }
    strix::serve::SessionHooks hooks() {
        using namespace strix::serve;
        SessionHooks h;
        h.identity={backend.identity().dump(),effective_config(backend,defaults,bool(drafts)).dump(),"gemma4-prompt-state-v1",1};
        if(turns) {
            const auto identity=backend.identity();
            const auto known_string=[&](const char* key) {const auto* p=identity.find(key);return p && p->is_string() && !p->as_string().empty();};
            // Identity comes from the loaded backend/assets and effective settings.
            // Missing asset identity must never become an invented cache key.
            if(!known_string("model_hash") || !known_string("rope_hash") || !known_string("identity") ||
                !known_string("backend") ||
                (identity.find("backend")->as_string()!="host-reference" && !backend.native_turn_work_bound()) ||
                !backend.exact_prompt_state(identity)) h.identity={};
            else h.identity.state_format="gemma4-complete-turn-state-v1";
            h.turn_cache=[this,bound=backend.identity().dump()](const SessionView& v)->std::optional<SessionTurnCache>{
                const auto t=task(v.job);
                if(backend.identity().dump()!=bound || !t->turn || !t->turn->metadata.known() || !turn_headroom()) return {};
                return SessionTurnCache{t->turn->metadata,turn_config.max_state_bytes};
            };
            h.turn_checkpoint=[this,bound=backend.identity().dump()](const SessionView& v,session::FinishReason reason){
                const auto t=task(v.job);
                if(backend.identity().dump()!=bound || reason==session::FinishReason::none || reason==session::FinishReason::cancelled ||
                    !t->ended || !t->chat->complete_turn() || t->cancelled || t->chat->disconnected() ||
                    v.job.cache_retention==CacheRetention::no_store || !turn_headroom()) return false;
                const auto payload_bound=session_engine->turn_retained_bound(v.state);
                return payload_bound && *payload_bound && *payload_bound<=turn_config.max_state_bytes;
            };
            // This sealed-only producer MUST run after commit, never in the
            // pre-commit turn_checkpoint admission hook above.
            h.turn_snapshot=[this,bound=backend.identity().dump()](const SessionView& v){
                return backend.identity().dump()==bound && session_engine->turn_cache_candidate(v.state);};
        }
        h.validate=[](const GenerationJob& j){const auto t=task(j);
            if(j.prompt!=t->phase.prompt || j.stop_tokens!=t->phase.stop_ids)
                throw std::invalid_argument("Gemma4 context differs from admitted prompt");};
        h.initial_allowance=[](const GenerationJob& j){return std::uint32_t(task(j)->phase.max_tokens);};
        h.opened=[this](const SessionView& v){auto t=task(v.job);t->handle=v.state;t->admitted=steps;
            t->steps=t->width_sum=t->width_max=t->shared_prefill=0;t->prompt_kept=false;
            t->phase.retain_prompt_prefix=prefix_cache && !turns && v.job.cache_retention!=CacheRetention::no_store;
            session_engine->prepare(v.state,t->phase);};
        h.ready=[this](const SessionView& v){session_engine->start(v.state);};
        h.initial_cursor=[this](const SessionView& v){return session_engine->initial_cursor(v.state);};
        h.cancelled=[](const SessionView& v){auto t=task(v.job);return t->cancelled.load() || t->chat->disconnected() || (t->client_gone && t->client_gone());};
        h.prompt_restart_cache=true;
        h.schedule=[this](std::span<const SessionView> views){
            std::size_t prefills=0;for(const auto& v:views) if(session_engine->result(v.state).frontier+1<v.job.prompt.size())++prefills;
            SessionWork work{SessionPhase::mixed,{},{}};
            for(std::size_t i=0;i<views.size();++i){const auto& v=views[i];auto t=task(v.job);
                ++t->steps;t->width_sum+=views.size();t->width_max=std::max<std::uint64_t>(t->width_max,views.size());
                const bool prefill=session_engine->result(v.state).frontier+1<v.job.prompt.size();
                t->shared_prefill+=prefills>(prefill?1U:0U)?1:0;work.lanes.push_back(i);}
            ++steps;return std::vector<SessionWork>{std::move(work)};
        };
        h.prompt_checkpoint=[this](const SessionView& v,SessionCheckpoint boundary){auto t=task(v.job);
            const auto& r=session_engine->result(v.state);const bool same=session_engine->matches_decode();
            if(boundary==SessionCheckpoint::progress){const auto chunk=session_engine->chunk_rows();
                if(t->prompt_kept || r.status==Status::failed || r.frontier<=r.cached_tokens ||
                    !(same?r.frontier+1>=v.job.prompt.size():r.prefill_frontier==r.frontier &&
                        session::prompt_windows::last_aligned_checkpoint(r.frontier,v.job.prompt.size(),chunk)))return false;
                t->prompt_kept=true;
            } else if(!same || (r.status!=Status::stopped && r.status!=Status::length))return false;
            return session_engine->cache_candidate(v.state);
        };
        h.continuation=[this](const SessionView& v,session::FinishReason)->std::optional<SessionContinuation>{auto t=task(v.job);
            const auto& r=session_engine->result(v.state);(void)t->chat->absorb(r);
            if(t->chat->end_phase(r,phase_receipt(*t))){t->phase=t->chat->phase_request();
                return SessionContinuation{t->phase.prompt,t->phase.stop_ids,std::uint32_t(t->phase.max_tokens),SessionContinuation::Mode::restart};}
            t->result=t->chat->take();t->ended=true;return std::nullopt;
        };
        h.receipt=[this](const SessionView& v,GenerationStats& stats){auto t=task(v.job);
            if(!t->ended){const auto& r=session_engine->result(v.state);(void)t->chat->absorb(r);
                (void)t->chat->end_phase(r,phase_receipt(*t));t->result=t->chat->take();t->ended=true;}
            stats.prompt_tokens=t->result.prompt_tokens;stats.generated_tokens=t->result.ids.size();stats.finish=t->result.finish;
            if (v.job.sampling.temperature > 0) stats.sampling = "sampling-v1";
            t->output->parsed=gemma4::serve::shared_output(t->result.output);
            auto phases=Json::array();for(const auto& phase:t->result.receipts)phases.push(phase);
            auto ids=Json::array();for(const auto id:t->result.ids)ids.push(std::uint64_t(id));
            t->output->receipt=Json(Json::Object{{"phases",phases},{"budget_continued",t->result.budget_continued},{"generated_ids",ids}});
            if (v.job.sampling.temperature > 0) t->output->receipt.set("sampling",Json(stats.sampling));
            stats.cached_tokens=0;for(const auto& phase:t->result.receipts)
                if(const auto* cached=phase.find("serve_prefix"))stats.cached_tokens+=std::uint64_t(cached->find("cached_tokens")->as_int());
        };
        return h;
    }
    bool turn_headroom() const noexcept {
        try {
            const auto payload=turn_config.max_state_bytes;
            const auto work=session_engine->turn_work_bound();
            // All slots may retain a candidate until release. Four extra copies
            // cover rollback/restore installation, candidate and index staging.
            // Cache retained charge is a SEPARATE finite policy budget.
            const auto copies=std::uint64_t(slots)+4;
            return memory::fits(work,payload,copies,turn_config.max_transient_bytes);
        } catch(...) {return false;}
    }
    Impl(Backend& b, std::shared_ptr<const gemma4::serve::Tokenizer> t, DraftFactory d, DraftMode m, std::string name, Request settings,
        strix::serve::DeploymentCallbacks callbacks, Api::Owner owner, TurnCacheConfig cache, std::size_t requested_slots)
        : backend(b), adapter(t), drafts(std::move(d)), mode(m), defaults(std::move(settings)), turn_config(std::move(cache)), model(std::move(name)),
          deployment(std::move(callbacks)), slots(serve_slots(requested_slots, backend, bool(drafts))) {
        const auto shared_tokenizer=gemma4::serve::api_tokenizer(t);
        if (!deployment.capacity_provider) deployment.capacity_provider = [this] {
            const auto q = queue.snapshot();return strix::serve::ServeCapacity{slots,q.running,std::nullopt,q.queued};};
        if (backend.uses_packed_serve()) configure_packed();
        else configure_legacy();
        frontend=std::make_unique<strix::serve::ApiService>(api_config(),strix::serve::ApiTokenizerBinding(shared_tokenizer),queue,
            backend.config().max_positions,packed ? packed_backend->supports_final_logits() : session_engine->supports_sampling());
        if(owner==Api::Owner::standalone) worker=std::thread([this]{
            try {runtime().run();} catch(...) {queue.shutdown();}
        });
    }
    void configure_legacy() {
        if (const auto notice = legacy_serve_route_notice(backend, slots); !notice.empty())
            std::fprintf(stderr, "%s\n", notice.c_str());
        session_engine=std::make_unique<SessionEngine>(backend,drafts,costs,backend_mutex,slots,prefill_per_step,prefill_rows);
        session::Policy policy;policy.enabled=prefix_cache;policy.max_entries=16;policy.max_bytes=prefix_bytes;
        policy.leave_one_token=true;policy.replace_duplicates=true;policy.retain_one_oversize=true;policy.charge_token_bytes=false;
        turns=turn_config.policy.enabled && turn_config.policy.completed_turns;
        if(turns) {
            policy=turn_config.policy;
            // Invalid bounded configuration safely declines the turn route.
            // Do not fall back to the old environment-controlled prompt cache.
            if(!policy.max_entries || policy.max_entries==UINT64_MAX || !policy.max_bytes || policy.max_bytes==UINT64_MAX ||
               !turn_config.request || !turn_headroom()) policy.enabled=false;
        }
        session_runtime=std::make_unique<strix::serve::SessionRuntime>(queue,*session_engine,session_engine->store(),policy,hooks());

    }
    ~Impl() {
        runtime().shutdown();if(worker.joinable())worker.join();
    }
    strix::serve::ApiConfig api_config() {
        using namespace strix::serve;
        ApiConfig c;
        if (packed) packed->configure_api(c);
        else c.status_slots = static_cast<std::uint32_t>(slots);
        c.deployment=deployment;c.model_id=model;c.default_thinking=false;
        c.reasoning_end_marker="<channel|>";
        c.chat_extension_fields={"dflash","thinking_budget","chat_template_kwargs","enable_thinking","preserve_thinking","conversational_mode"};
        c.default_max_tokens=std::uint32_t(defaults.max_tokens);
        configure_serial_sampling(c,defaults.sampling.policy(),defaults.sampling.explicit_temperature);
        c.minimum_prompt_tokens=packed ? 2U : 1U;
        // The family handler rejects active transforms, even on a packed backend with readable logits.
        c.engine_logit_transforms=false;
        c.engine_sampled_transforms=false;
        c.request_timings=true;c.strict_context_limit=true;c.strict_request_json=true;c.compact_chat_envelope=true;c.chat_id_prefix="chatcmpl-g4-";
        c.sse_keepalive_seconds=0;c.sse_progress_seconds=0;
        c.capabilities_extra=[this, cohort = std::move(c.capabilities_extra)](Json& out) {
            if (cohort) cohort(out);
            out.set("identity",*effective_config(backend,defaults,bool(drafts)).find("decode_identity"));
            auto resolved=effective_config(backend,defaults,bool(drafts),slots);
            auto stops=Json::array();
            for(auto id:adapter.stop_ids()) stops.push(std::uint64_t(id));
            resolved.set("stop_ids",stops);
            out.set("dflash",resolved);
            out.set("serve_route",packed ? "packed" : "coordinator");
            out.set("decode_slots",std::uint64_t(slots));
            out.set("features",backend.identity().find("feature_identity")?*backend.identity().find("feature_identity"):Json());
            const auto caps = runtime().capabilities();
            out.set("session_sampling",Json(Json::Object{{"temperature",caps.temperature},{"top_p",caps.top_p},
                {"top_k",caps.top_k},{"min_p",caps.min_p},{"seed",caps.seed}}));
            if (packed) out.set("serve_scheduler", packed_slots ? "packed-slot" : "fixed-kv-mtp");
            out.set("thinking_budget", !packed);
            if (!packed) out.set("thinking_budget_policy","checked-two-phase-continuation");
        };
        c.validate_request=[this](const HttpRequest& request,const Json& body) {
            if(body.find("model") && get(body,"model").as_string()!=model)
                throw RequestFieldError("model","unknown model");
            if(request.path=="/detokenize" || request.path=="/tokenize")return;
            if(request.path!="/v1/chat/completions" && request.path!="/v1/completions" &&
                request.path!="/v1/messages" && request.path!="/v1/responses")return;
            refuse_unexecuted(body,false,false);
            if (packed && body.find("thinking_budget"))
                throw RequestFieldError("thinking_budget", "two-phase thinking is unavailable in the CUDA cohort");
            for(const auto& [key,value]:body.as_object()) {
                (void)value;
                // Shared protocol and presentation fields, then the Gemma family's own chat fields.
                bool known=is_route_field(request.path,key) || is_presentation_field(key);
                for(const auto* name:{"enable_thinking","preserve_thinking","conversational_mode","thinking_budget",
                    "chat_template_kwargs","dflash","strix"})known|=key==name;
                if(!known && strict_fields)throw RequestFieldError(key,"unsupported field: "+key);
                if(!known)warn_ignored_field(key);
            }
            if(body.find("max_tokens") && body.find("max_completion_tokens"))
                throw RequestFieldError("max_tokens","choose one max token field");
            for(const auto* name:{"max_tokens","max_completion_tokens","max_output_tokens","n"})if(const auto* v=body.find(name)) {
                const auto n=unsigned_integer(*v,name,UINT32_MAX);
                if(!n || (std::string(name)=="n" && n!=1))throw RequestFieldError(name,std::string("invalid ")+name);
            }
            if(const auto* t=body.find("thinking")) {
                if(!t->is_object())throw RequestFieldError("thinking","thinking must be an object");
                for(const auto& [key,value]:t->as_object()) {
                    if(key!="type")throw RequestFieldError("thinking."+key,"unsupported thinking field: "+key);
                    if(!value.is_string() || (value.as_string()!="enabled" && value.as_string()!="disabled"))
                        throw RequestFieldError("thinking.type","thinking.type must be enabled or disabled");
                }
            }
            if(const auto* stream=body.find("stream");stream && !stream->is_bool())throw RequestFieldError("stream","stream must be a boolean");
            if(request.path=="/v1/completions")for(const auto* key:{"enable_thinking","preserve_thinking","conversational_mode","thinking_budget","chat_template_kwargs","tools","tool_choice","messages"})
                if(body.find(key))throw RequestFieldError(key,std::string("unsupported completion field: ")+key);
            if(const auto* options=body.find("stream_options"))for(const auto& [key,value]:options->as_object())
                if(key!="include_usage" || !value.is_bool())throw RequestFieldError("stream_options."+key,"unsupported stream_options");
        };
        c.prepare_chat=[this](const Json& body) {
            // Shared protocol normalizers already own their envelopes. Only the
            // normalized family chat/template values enter the typed context.
            Json family=Json::object();
            for(const auto* name:{"messages","tools","tool_choice","enable_thinking","preserve_thinking",
                "conversational_mode","thinking_budget","chat_template_kwargs","dflash","max_tokens","max_completion_tokens"})
                if(const auto* v=body.find(name))family.set(name,*v);
            auto t=std::make_shared<Task>();t->request=parse_chat_request(family,mode,defaults);
            t->prepared=adapter.prepare(t->request.input);
            const auto& prepared=*t->prepared;
            ApiChatPrompt out;out.tokens=prepared.ids;out.thinking=t->request.input.enable_thinking;
            out.tools=t->request.input.tools;out.context=t;return out;
        };
        c.prepare_job=[this](const HttpRequest& request,const Json& body,GenerationJob& job) {
            auto t=std::dynamic_pointer_cast<Task>(job.family_context);
            const bool chat_context=bool(t);
            std::optional<gemma4::serve::PreparedPrompt> prepared;
            if(!t) {
                t=std::make_shared<Task>();t->request.generation=defaults;
                t->request.generation.dflash=mode;
                if(const auto* d=body.find("dflash")) {
                    const auto& value=d->as_string();
                    if(value!="on" && value!="off" && value!="auto")throw RequestFieldError("dflash","dflash must be on/off/auto");
                    t->request.generation.dflash=value=="on"?DraftMode::on:value=="off"?DraftMode::off:DraftMode::automatic;
                }
                prepared.emplace();prepared->ids=job.prompt;prepared->stop_ids=adapter.stop_ids();
            } else {
                prepared=std::move(t->prepared);
            }
            t->request.generation.max_tokens=job.max_tokens;
            t->request.generation.sampling=sampling_from_request(job.sampling,defaults.sampling.draws);
            t->request.generation.sampling.validate();
            if (packed_slots && t->request.generation.dflash == DraftMode::on)
                throw RequestFieldError("dflash", "dflash on is unavailable in the CUDA cohort");
            if(t->request.generation.dflash==DraftMode::on && (!drafts || !dflash::enabled_from_environment()))
                throw RequestFieldError("dflash","DFlash on requires a drafter. Set dflash to off or auto.");
            t->client_gone=turns?job.client_gone:Cancelled{}; // preserve the opt-in cache probe boundary
            if(turns && chat_context && turn_config.request) {
                try {t->turn=turn_config.request(request,t->request);} catch(...) {t->turn.reset();}
            }
            if(t->turn && job.cache_retention!=CacheRetention::no_store)job.cache_retention=t->turn->retention;
            // A host stop string may end presentation before a queued phase is
            // observed; never retain that partial presentation as a full turn.
            if(!chat_context || body.find("stop") || body.find("stop_sequences"))job.cache_retention=CacheRetention::no_store;
            auto output=t->output;
            output->tool_frames_parsed=true;
            t->chat=std::make_unique<ChatJob>(adapter,t->request,[output](const gemma4::serve::OutputDelta& delta) {
                output->publish(gemma4::serve::shared_delta(delta));return true;
            },std::move(prepared));
            output->consume_tokens=[this, context=std::weak_ptr<Task>(t)](std::span<const std::uint32_t> ids) {
                const auto task=context.lock();
                if (!task) return false;
                if (!packed) return task->chat->absorb(session_engine->result(task->handle));
                auto& result = task->packed_result;
                result.ids.insert(result.ids.end(), ids.begin(), ids.end());
                return task->chat->absorb(result);
            };
            if (packed) {
                output->finish_tokens=[context=std::weak_ptr<Task>(t)] {
                    const auto task=context.lock();
                    if (!task || task->ended) return;
                    auto& phase = task->packed_result;
                    phase.status = Status::stopped;
                    (void)task->chat->absorb(phase);
                    (void)task->chat->end_phase(phase, Json::object());
                    task->result = task->chat->take();
                    task->ended = true;
                    task->output->parsed = gemma4::serve::shared_output(task->result.output);
                };
            }
            t->allow_skeleton = packed && !turns && !t->request.thinking_budget &&
                !body.find("tools") && !body.find("tool_choice");
            output->skeleton_safe = t->allow_skeleton;
            t->phase=t->chat->phase_request();job.prompt=t->phase.prompt;job.stop_tokens=t->phase.stop_ids;
            job.family_context=t;job.output=output;
        };
        c.engine_routes=[this](const HttpRequest& request,HttpResponseWriter& writer) {
            if(request.method!="POST" || request.path!="/v1/gemma4/features")return false;
            try {
            QueueExternalWork work(queue);
            if(!work)throw ApiRouteError(503,"the server is draining or shutting down");
            const auto parsed=features::parse_request(parse_json_unique(request.body),&adapter);
            features::Result result;
            {std::lock_guard lock(backend_mutex);
                if(!feature_exporter)feature_exporter=std::make_unique<features::Exporter>(backend,features::backend_identity(backend));
                result=feature_exporter->export_features(parsed);}
            writer.send(200,"application/json",result.json().dump());return true;
            } catch(const JsonError& error) {throw ApiRouteError(400,error.what());}
              catch(const std::invalid_argument& error) {throw ApiRouteError(400,error.what());}
        };
        return c;
    }

};
Api::Api(Backend& b, std::shared_ptr<const gemma4::serve::Tokenizer> t, DraftFactory d, DraftMode m, std::string name, Request defaults,
    strix::serve::DeploymentCallbacks deployment, Owner owner, TurnCacheConfig turn_cache, std::size_t slots)
    : impl_(std::make_unique<Impl>(b,std::move(t),std::move(d),m,std::move(name),std::move(defaults),std::move(deployment),owner,std::move(turn_cache),slots)) {}
Api::~Api() = default;
strix::serve::SessionRuntime& Api::runtime(){return impl_->runtime();}
void Api::handle(const HttpRequest& r, HttpResponseWriter& w) { impl_->frontend->handle(r,w); }
} // namespace strix::gemma4::engine
