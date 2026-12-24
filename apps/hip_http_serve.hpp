#pragma once
// --http-serve: the OpenAI/Anthropic-compatible HTTP front end (strix_serve) over the MTP bridge's
// request runner. The bridge thread executes the generation queue; HTTP connections run on their
// own threads and only exchange tokens with it through tickets (docs/engine/serving/serving.md).
#if defined(STRIX_QWEN_VISION_SERVE)
#include "qwen/vision/qwen_serve_vision.hpp"
#endif
#include "strix/qwen_resident_decode.hpp"
#include "strix/pair/disaggregate_serve.hpp"
#include "hip_decode_options.hpp"
#include "strix/device/dispatch_keepalive_lifecycle.hpp"
#include "http_session_completion.hpp"
#include "qwen_effective_config.hpp"
#include "hip_mtp_decode_bridge.hpp"
#include "hip_mtp_cohort_backend.hpp"
#include "strix/spec/mtp/resident_causal.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "rtx_state_import_routes.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/rtx_prefill_client.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/session_api.hpp"
#include "strix/serve/native_batch_owner.hpp"
#include "qwen/session_service.hpp"
#include "../src/core/host_lane.hpp"
#include "qwen_service_health.hpp"
#include "qwen_rotary_capabilities.hpp"
#include "qwen_moe_route_bf16.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/serial_target.hpp"
#include "strix/serve/group_member_outcomes.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/request_fields.hpp"
#include "strix/serve/serial_session_owner.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/startup_warmup.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strix::decode_cli {

inline void append_mtp_pool_receipt(serve::GenerationStats& stats, const MtpServeResult& result) {
    stats.declined.insert(stats.declined.end(), result.declined.begin(), result.declined.end());
    if (result.history_copy) {
        stats.engine_extra.emplace_back("mtp_history_copy",mtp_history_copy_receipt(&*result.history_copy));
    }
    if (!result.paged_lookup.empty()) stats.engine_extra.emplace_back("mtp_paged_lookup",result.paged_lookup);
    if (!result.burst_depth.empty()) stats.engine_extra.emplace_back("mtp_burst_depth",result.burst_depth);
    if (result.qsa_mtp_pool_active || result.history_copy || serve::cycle_receipt_enabled())
        stats.engine_extra.emplace_back("mtp_paid_drafts",std::to_string(result.paid_drafts));
    if (!result.qsa_mtp_pool_active) return;
    std::string rows="{";
    for(std::size_t r=1;r<result.chosen_window_rows.size();++r)
        rows+=(r>1?",":"")+std::string("\"")+std::to_string(r)+"\":"+std::to_string(result.chosen_window_rows[r]);
    stats.engine_extra.emplace_back("mtp_chosen_window_rows_histogram",rows+"}");
    if (serve::cycle_receipt_enabled()) {
        const auto verify_wall = result.verify_wall.json();
        if (verify_wall != "{}") stats.engine_extra.emplace_back("mtp_verify_wall_by_chosen_rows", verify_wall);
    }
}

inline void add_prefill_capabilities(serve::Json& out) {
    const auto fields = serve::parse_json("{" + prefill_identity_fields(prefill_options_active()) + "," + http_exact_prefill_fields() + "}");
    for (const auto& [key, value] : fields.as_object()) out.set(key, value);
    out.set("prefill_override_scope", serve::Json("server-level only"));
    out.set("prefill_regime_scope", serve::Json("tiled prompt length"));
}

inline void add_prefill_stats(serve::GenerationStats& stats, const MtpServeResult& result) {
    const auto* policy = result.prefill_policy ? &*result.prefill_policy : nullptr;
    const RequestPrefillScope prefill_scope(policy);
    const auto fields = serve::parse_json("{" + prefill_identity_fields(prefill_options_active()) + "," + http_exact_prefill_fields() + "}");
    for (const auto& [key, value] : fields.as_object()) stats.engine_extra.emplace_back(key, value.dump());
    if (policy) stats.engine_extra.emplace_back("prefill_moe_route_bf16_effective", policy->moe_route_bf16 ? "true" : "false");
    if (!result.terminal_logits_digest.empty())
        stats.engine_extra.emplace_back("terminal_logits_digest", serve::Json(result.terminal_logits_digest).dump());
}

inline void bind_http_q8_decode_layout(serve::ApiConfig& config, const Options& options) {
    constexpr std::string_view field = "q8_decode_layout";
    const auto layout = qwen::profile::q8_layout(options.product_profile);
    auto capabilities = std::move(config.capabilities_extra);
    config.capabilities_extra = [capabilities = std::move(capabilities), layout,
        labeled = options.q8_planes4_tensors](serve::Json& out) {
        if (capabilities) capabilities(out);
        out.set("q8_decode_layout", serve::Json(std::string(q8_weight_projection_organization::decode_layout_name(layout))));
        out.set("q8_planes4_tensors", serve::Json(static_cast<std::uint64_t>(labeled)));
        out.set("q8_decode_layout_scope", serve::Json("model-load"));
    };
    config.chat_extension_fields.emplace_back(field);
    auto validate = std::move(config.validate_request);
    config.validate_request = [validate = std::move(validate), layout, field](const serve::HttpRequest& request,
        const serve::Json& body) {
        if (validate) validate(request, body);
        const auto* value = body.find(field);
        if (!value) return;
        if (!value->is_string() || value->as_string().empty())
            throw serve::RequestFieldError(std::string(field), "q8_decode_layout must be native or planes4");
        q8_decode::Layout requested;
        try {
            requested = q8_weight_projection_organization::resolve_decode_layout(value->as_string());
        } catch (const std::invalid_argument& error) {
            throw serve::RequestFieldError(std::string(field), error.what());
        }
        if (requested != layout)
            throw serve::RequestFieldError(std::string(field), "q8_decode_layout must match the server's model-load layout");
    };
}

// Used only on the bridge thread. The tokenizer-wide trie is built lazily once
// per server; mutable selection frontiers are created afresh for each request.
class HttpConstraintRequests {
public:
    HttpConstraintRequests(std::shared_ptr<const serve::BpeTokenizer> tokenizer,bool argmax_first)
        : tokenizer_(std::move(tokenizer)),argmax_first_(argmax_first) {
        // Masks one step ahead (exact): on by default, STRIX_CONSTRAINT_MASK_AHEAD=0 builds every mask on the
        // selecting thread as before. The walks run on the host lane's background threads: one walk can take far
        // longer than a decode step, which the lane's critical threads (row folds) must never wait for. A lane that
        // runs jobs inline (STRIX_HOST_LANE=0, no background threads) gives nothing to run ahead on.
        // Ranked membership (opt-in, with --http-selection-fast): STRIX_CONSTRAINT_RANKED=N checks the N next-best
        // logits of a refused row before walking a mask (0..4096; default 0 = always walk, the refusals of a full
        // walk). Both settings are read strictly and recorded by the shared environment registry.
        const auto policy=serve::constraint_selection_policy_from_environment();
        const auto& lane=core::shared_host_lane().config();
        ahead_=policy.mask_ahead && lane.enabled && lane.background_threads>0;
        ranked_=policy.ranked;
        std::fprintf(stderr,"constraint mask ahead: %s, ranked membership: %u\n",ahead_?"on":"off",argmax_first_?ranked_:0U);
    }
    bool available(std::span<const std::uint32_t> stops) const {return serve::thinking_closure_usable(*tokenizer_,stops);}
    std::shared_ptr<MtpConstraintRow> make(const std::shared_ptr<const serve::ConstraintSpec>& spec) {
        if(!spec) return {};
        if(!trie_) trie_=std::make_shared<serve::TokenByteTrie>(*tokenizer_,spec->eos_ids);
        auto selection=std::make_shared<serve::ConstraintSelection>(spec,trie_,tokenizer_);
        selection->set_argmax_first(argmax_first_);
        selection->set_ranked(ranked_);
        if(ahead_) selection->set_mask_ahead([](std::function<void()> job) {
            (void)core::shared_host_lane().submit(core::HostPriority::background,std::move(job));
        });
        return std::make_shared<MtpConstraintRow>(std::move(selection));
    }
private:
    std::shared_ptr<const serve::BpeTokenizer> tokenizer_;
    std::shared_ptr<const serve::TokenByteTrie> trie_;
    bool argmax_first_;
    unsigned ranked_=0;
    bool ahead_=false;
};
// Execution failures stop the server; constraint refusals carry request-local receipts.
class MtpBridgeEngine final : public serve::GenerationEngine {
public:
    MtpBridgeEngine(const MtpServeRunner& run, std::uint64_t context_tokens,
        HttpConstraintRequests& constraints, bool enabled, bool thinking_enabled, bool selection_mtp_available,
        serve::BackendProbeSlot* probe = nullptr, strix::qwen::profile::Resolution profile = {},
        bool samples = false, TokenSamplerOptions sampler_options = {},
        std::optional<MtpFrameDraftConfig> frame_draft = {})
        : run_(run), context_(context_tokens), constraints_(constraints), constraints_enabled_(enabled),
          thinking_enabled_(thinking_enabled), selection_mtp_available_(selection_mtp_available), probe_(probe),
          profile_(std::move(profile)), samples_(samples), sampler_options_(sampler_options), frame_draft_(frame_draft) {}
    serve::GenerationStats generate(serve::GenerationJob& job) override {
        if (failed_.load()) throw std::runtime_error("the engine failed during an earlier request; restart the server");
        if (job.prompt.empty() || job.prompt.size() >= context_) throw std::invalid_argument("prompt is empty or fills the context");
        MtpServeRequest request;
        request.backend_probe = probe_;
        request.constraint = constraints_.make(job.constraint);
        if (samples_) request.sampler = serve::make_job_sampler(job.sampling, sampler_options_);
        request.on_admitted = job.on_admitted;
        request.session_id = job.session_id;
        request.cache_conversation = job.cache_conversation;
        request.cache_retention = job.cache_retention;
        request.prompt = job.prompt;
        request.stable_prefix = job.stable_prefix;
        request.ephemeral_prefix = job.ephemeral_prefix;
        request.prefix_intermediate_limit = job.prefix_intermediate_limit;
        request.message_starts = job.message_starts;
        request.max_tokens = job.max_tokens;
        request.stop_tokens = job.stop_tokens;
        request.ngram_draft = job.ngram_draft;
        if(job.tool_draft.value_or(request.sampler && mtp_sampled_tool_draft_default()))
            request.frame_draft=frame_draft_;
        request.on_tokens = job.on_tokens;
        request.on_progress = job.on_progress;
        MtpServeResult result;
        try {
            result = run_(request);
        } catch (const SessionApiError& e) {
            serve::GenerationStats stats;
            stats.engine_extra.emplace_back("profile", profile_.json());
            stats.prompt_tokens=job.prompt.size(); stats.finish="admission_refused";
            stats.error_status=e.status; stats.error_code=e.code;
            throw serve::GenerationRequestError(std::move(stats),e.what());
        } catch (...) {
            failed_.store(true);
            if (probe_) probe_->fail();
            if (!request.constraint) throw;
            serve::GenerationStats stats;
            stats.engine_extra.emplace_back("profile", profile_.json());
            add_prefill_stats(stats, result);
            stats.prompt_tokens = job.prompt.size();
            stats.finish = "execution_failure";
            stats.constraint = request.constraint->verdict(stats.finish);
            try { throw; }
            catch (const std::exception& e) { throw serve::GenerationRequestError(std::move(stats), e.what()); }
            catch (...) { throw serve::GenerationRequestError(std::move(stats), "engine failure"); }
        }
        serve::GenerationStats stats;
        stats.engine_extra.emplace_back("profile", profile_.json());
        add_prefill_stats(stats, result);
        stats.prompt_tokens = job.prompt.size();
        stats.cached_tokens = result.restored_tokens;
        stats.generated_tokens = result.generated_tokens;
        stats.cycles = result.cycles;
        stats.proposed = result.proposed;
        stats.accepted = result.accepted;
        append_mtp_pool_receipt(stats,result);
        stats.ngram_rows = result.ngram_rows;
        stats.ngram_accepted = result.ngram_accepted;
        stats.prefill_ms = result.prompt_ms;
        stats.decode_ms = result.decode_ms;
        stats.constraint = result.constraint;
        stats.finish = result.finish;
        stats.sampling = job.constraint && job.constraint->transform.active() ? "greedy-logit-transform-v1" : "greedy";
        serve::record_job_sampling(stats, request.sampler.get());
        if (!result.final_state_digest.empty()) {
            stats.engine_extra.push_back({"final_state_digest", "\"" + result.final_state_digest + "\""});
            if (!result.final_target_state_digest.empty())
                stats.engine_extra.push_back({"final_target_state_digest", "\"" + result.final_target_state_digest + "\""});
            stats.engine_extra.push_back({"final_state_position", std::to_string(result.final_state_position)});
            if (!result.final_state_components.empty()) stats.engine_extra.push_back({"final_state_components", result.final_state_components});
        }
        if (!result.prompt_state_digest.empty())
            stats.engine_extra.push_back({"prompt_state_digest", "\"" + result.prompt_state_digest + "\""});
        if (!result.cache_refusal.empty()) stats.engine_extra.emplace_back("state_cache_refusal", serve::Json(result.cache_refusal).dump());
        if (!result.capture_refusal.empty())
            stats.engine_extra.emplace_back("state_cache_capture_refusal", serve::Json(result.capture_refusal).dump());
        if (!result.session_json.empty()) stats.engine_extra.emplace_back("session", result.session_json);
        if (!result.rtx_import_json.empty()) stats.engine_extra.emplace_back("rtx_import", result.rtx_import_json);
        if(!result.error.empty()) throw serve::GenerationRequestError(std::move(stats),result.error);
        return stats;
    }
    [[nodiscard]] std::uint64_t context_tokens() const override { return context_; }
    [[nodiscard]] bool supports_sampling() const override { return samples_; }
    [[nodiscard]] bool supports_thinking_budget() const override {return thinking_enabled_;}
    [[nodiscard]] bool supports_constraints() const override {return constraints_enabled_;}
    [[nodiscard]] std::vector<std::string> constraint_execution_routes() const override {return selection_mtp_available_?std::vector<std::string>{"mtp-host","serial-host"}:std::vector<std::string>{"serial-host"};}
    [[nodiscard]] bool failed() const noexcept { return failed_.load(); }
private:
    const MtpServeRunner& run_;
    std::uint64_t context_;
    HttpConstraintRequests& constraints_;
    bool constraints_enabled_;
    bool thinking_enabled_;
    bool selection_mtp_available_;
    std::atomic<bool> failed_{false};
    serve::BackendProbeSlot* probe_;
    strix::qwen::profile::Resolution profile_;
    bool samples_;
    TokenSamplerOptions sampler_options_;
    std::optional<MtpFrameDraftConfig> frame_draft_;
};

inline std::atomic<bool>& http_serve_stop_requested() {
    static std::atomic<bool> requested{false};
    return requested;
}
extern "C" inline void http_serve_signal(int) { http_serve_stop_requested().store(true); }

inline std::string read_http_api_key(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot read --http-api-key-file");
    std::string key((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' ')) key.pop_back();
    if (key.empty()) throw std::invalid_argument("--http-api-key-file is empty");
    return key;
}

inline bool handle_session_route(bool enabled, const MtpServeRunner& run,
    const serve::HttpRequest& request, serve::HttpResponseWriter& response) {
    if (enabled && (request.path == "/v1/sessions" || request.path == "/v1/cache/stats" || request.path.starts_with("/v1/sessions/"))) {
        try {
            // Route grammar, id rule and durability parsing are the shared strix::serve ones (404 on an unknown route).
            const auto parsed = serve::session_command(request.method, request.path, request.body);
            MtpServeRequest command;
            const auto& op = parsed.find("op")->as_string();
            command.session_operation = op == "ram_checkpoint" ? std::string("checkpoint") : op;
            if (const auto* id = parsed.find("id")) command.session_id = id->as_string();
            if (const auto* durability = parsed.find("durability")) command.session_durability = durability->as_string();
            response.send(200, "application/json", run(command).session_json);
        } catch (const SessionApiError& error) {
            response.send(error.status, "application/json", serve::session_error(error.code, error.what()).dump());
        } catch (const std::invalid_argument& error) {
            response.send(400, "application/json", serve::session_error("invalid_request", error.what()).dump());
        } catch (const std::exception& error) {
            const bool incompatible = std::string_view(error.what()).find("compatibility mismatch") != std::string_view::npos;
            const int status = incompatible ? 409 : 422;
            response.send(status, "application/json",
                serve::session_error(incompatible ? "session_incompatible" : "session_corrupt", error.what()).dump());
        }
        return true;
    }
    return false;
}


// Serves until SIGINT/SIGTERM or an engine failure (rethrown after the server stops).
class QwenHttpService final : public serve::SessionService {
public:
    QwenHttpService(const Options& options, serve::ApiService& api, serve::SessionRuntime& runtime,
        bool state_import, std::size_t slots, std::function<bool()> engine_failed,
        std::function<void(const serve::HttpServerConfig&, std::uint16_t)> on_listening = {},
        std::function<void(const serve::HttpServerConfig&)> on_configure = {})
        : options_(options), api_(api), runtime_(runtime), state_import_(state_import), slots_(slots),
          engine_failed_(std::move(engine_failed)), on_listening_(std::move(on_listening)),
          on_configure_(std::move(on_configure)) {}

    serve::SessionRuntime& runtime() override { return runtime_; }
    void handle(const serve::HttpRequest& request, serve::HttpResponseWriter& writer) override {
        api_.handle(request, writer);
    }
    void configure_listener(serve::HttpServerConfig& config) const override {
        if (options_.supplied_options.contains("--http-bind")) config.bind_address = options_.http_bind;
        if (options_.supplied_options.contains("--http-port")) config.port = static_cast<std::uint16_t>(options_.http_port);
        config.max_connections = options_.http_max_connections;
        // Import chunks of up to 256 MiB only on the opt-in route; reserve connection slots so saturated
        // client traffic cannot starve state-import callbacks.
        if (state_import_) {
            config.max_body_bytes = std::max<std::uint64_t>(config.max_body_bytes, 256ULL << 20U);
            config.reserved_connections = std::max(config.reserved_connections, 4U);
            config.reserved_route_prefix = "/admin/rtx-import";
        }
        if (on_configure_) on_configure_(config);
    }
    void listening(const serve::HttpServerConfig& config, std::uint16_t port) override {
        if (on_listening_) on_listening_(config, port);
        api_.set_state("ready");
        std::cerr << "strix serve: listening on " << config.bind_address << ':' << port << " model " << options_.http_model_id;
        if (slots_) std::cerr << " batch " << slots_;
        std::cerr << std::endl;
    }
    bool stop_requested() const noexcept override {
        if (engine_failed_()) {
            try { api_.set_state("failed"); } catch (...) {}
            return true;
        }
        return http_serve_stop_requested().load();
    }
    void stopped() override {
        if (engine_failed_()) throw std::runtime_error("strix serve stopped after an engine failure");
        std::cerr << "strix serve: stopped" << std::endl;
    }
private:
    const Options& options_;
    serve::ApiService& api_;
    serve::SessionRuntime& runtime_;
    bool state_import_;
    std::size_t slots_;
    std::function<bool()> engine_failed_;
    std::function<void(const serve::HttpServerConfig&, std::uint16_t)> on_listening_;
    std::function<void(const serve::HttpServerConfig&)> on_configure_;
};

// Wires opt-in --rtx-prefill offload into ApiConfig::prepare_job (strictly OFF when options.rtx_prefill_url is empty).
inline std::shared_ptr<serve::RtxPrefillClient> bind_qwen_rtx_prefill(const Options& options, serve::ApiConfig& config,
    const std::shared_ptr<RtxStateImportRegistry>& rtx_import,
    std::function<std::uint64_t(std::span<const std::uint32_t>)> cached_prefix_probe = {}) {
    if (options.rtx_prefill_url.empty() || !rtx_import) return {};
    serve::RtxPrefillOffloadConfig cfg;
    cfg.url = options.rtx_prefill_url;
    cfg.min_tokens = options.rtx_prefill_min_tokens;
    cfg.handoff_url = options.rtx_prefill_handoff;
    cfg.handoff_api_key = config.api_key;
    auto client = std::make_shared<serve::RtxPrefillClient>(std::move(cfg));
    const std::uint32_t align_block = options.prefix_cache_host_bytes
        ? static_cast<std::uint32_t>(options.prefix_cache_block_rows ? options.prefix_cache_block_rows : options.known_prefix_prefill_rows)
        : 0U;
    auto prev = std::move(config.prepare_job);
    config.prepare_job = [prev = std::move(prev), client, rtx_import, probe = std::move(cached_prefix_probe), align_block](
                             const serve::HttpRequest& req, const serve::Json& body, serve::GenerationJob& job) {
        if (prev) prev(req, body, job);
        if (job.embeds || !job.session_id.empty() || job.constraint || (job.client_gone && job.client_gone())) return;
        if (job.prompt.size() < client->min_tokens()) return;
        // Skip if an external caller already parked a state for this prompt, or if parked capacity is full
        // (never trigger an offload whose commit would evict another request's unclaimed parked state).
        if (rtx_import->parked_prefix_length(job.prompt) > 0U) return;
        if (rtx_import->parked_count() + rtx_import->in_flight_count() >= rtx_import->max_parked()) return;
        const std::uint64_t cached = probe ? probe(job.prompt) : 0U;
        const std::uint64_t uncached = job.prompt.size() > cached ? job.prompt.size() - cached : 0U;
        if (uncached < client->min_tokens()) return;
        (void)client->try_prefill(job.prompt, uncached, job.max_tokens, align_block);
    };
    return client;
}

// An image job (GenerationJob::embeds) run as one request on this thread: its virtual ids resolve to vocabulary ids and
// the backend's image prompt opens on this thread for that request only (rows splice, per-row rotary). The bridge's
// runner keys the prefix state cache and sessions by the open prompt's vision::image_cache_key
// (active_image_cache_key: same images at the same positions share a prefix; a text prompt never matches). Single
// route and the batch route's named session turns.
inline serve::GenerationStats generate_image_job(MtpBridgeEngine& inner, const ImageRequestScope& scope, serve::GenerationJob& job) {
    if (!scope) throw std::invalid_argument("unsupported or invalid request field: embeds");
    ImageRequestPrompt request = scope(job.prompt, job.embeds, true);
    const std::shared_ptr<void> hooks = std::move(request.prompt);
    serve::GenerationJob image = job;
    image.prompt = std::move(request.tokens);
    image.embeds = nullptr;
    image.ngram_draft = false;
    return inner.generate(image);
}
// The batch route's helpers of its native-control binding (the binding names them only).
// A named (session) job: an image job opens its prompt on this, the bridge, thread between batch jobs.
inline serve::GenerationStats generate_named_job(MtpBridgeEngine& engine, const Options& options, serve::GenerationJob& job) {
    return job.embeds ? generate_image_job(engine, options.image_request_scope, job) : engine.generate(job);
}
// The runner takes image jobs (--vision with its image prompt scope).
inline bool batch_embed_rows(const Options& options) noexcept {
    return !options.vision_projector.empty() && static_cast<bool>(options.image_request_scope);
}
// An image job of the batch route: the request's vocabulary ids and its image prompt (deferred: uploaded at admission
// on the bridge thread, entered by its own slot steps only; its key, vision::image_cache_key, keys the prefix cache and
// in-flight joins). Invalid content finishes the job with a 400 and returns false.
inline bool bind_batch_image_request(const Options& options, const serve::GenerationJob& job, MtpBatchRequest& request,
                                     serve::NativeBatchOwner::Callbacks& callbacks) {
    try {
        if (!options.image_request_scope) throw std::invalid_argument("unsupported or invalid request field: embeds");
        ImageRequestPrompt image = options.image_request_scope(job.prompt, job.embeds, false);
        request.prompt = std::move(image.tokens);
        request.image = std::static_pointer_cast<HipImagePrompt>(std::move(image.prompt));
        if (!request.image) throw std::logic_error("image request without an image prompt");
        request.cache_key = request.image->cache_key();
        return true;
    } catch (const std::exception& e) {
        serve::GenerationStats stats;
        stats.prompt_tokens = job.prompt.size();
        stats.finish = "admission_refused";
        stats.error_status = 400;
        stats.error_code = "invalid_request_error";
        callbacks.finish(std::move(stats), e.what());
        return false;
    }
}
// Image prompts of the serial route (--vision): wraps the bridge engine. A job with GenerationJob::embeds runs through
// generate_image_job; every other job passes through unchanged.
class ImagePromptEngine final : public serve::GenerationEngine {
public:
    ImagePromptEngine(MtpBridgeEngine& inner, ImageRequestScope scope) : inner_(inner), scope_(std::move(scope)) {}
    serve::GenerationStats generate(serve::GenerationJob& job) override {
        if (!job.embeds) return inner_.generate(job);
        return generate_image_job(inner_, scope_, job);
    }
    [[nodiscard]] std::uint64_t context_tokens() const override { return inner_.context_tokens(); }
    [[nodiscard]] bool supports_sampling() const override { return inner_.supports_sampling(); }
    [[nodiscard]] bool supports_thinking_budget() const override { return inner_.supports_thinking_budget(); }
    [[nodiscard]] bool supports_constraints() const override { return inner_.supports_constraints(); }
    [[nodiscard]] std::vector<std::string> constraint_execution_routes() const override { return inner_.constraint_execution_routes(); }
    [[nodiscard]] bool supports_embed_rows() const override { return static_cast<bool>(scope_); }
    [[nodiscard]] bool failed() const noexcept { return inner_.failed(); }
    void set_scope(ImageRequestScope scope) { scope_ = std::move(scope); }

private:
    MtpBridgeEngine& inner_;
    ImageRequestScope scope_;
};

inline void run_http_service(const Options& options, QwenHttpService& service,
    const std::function<void()>& before_listen, const serve::ServiceFactory::ServeScoped* scoped) {
    if (before_listen) before_listen();
    http_serve_stop_requested().store(false);
    struct Signals {
        decltype(&http_serve_signal) interrupt = std::signal(SIGINT, http_serve_signal);
        decltype(&http_serve_signal) terminate = std::signal(SIGTERM, http_serve_signal);
        ~Signals() {
            if (interrupt != SIG_ERR) std::signal(SIGINT, interrupt);
            if (terminate != SIG_ERR) std::signal(SIGTERM, terminate);
        }
    } signals;
    if (scoped) { (*scoped)(service); return; }
    serve::HttpServerConfig config;
    config.bind_address = options.http_bind;
    config.port = static_cast<std::uint16_t>(options.http_port);
    service.configure_listener(config);
    serve::serve_session(config, service, true);
}

// One serial request at a time. Both single and paired targets report the
// committed state position after the final token's callback.
template<class Submit>
inline MtpServeResult run_serial_http_request(const MtpServeRequest& request, bool accepted, std::uint64_t context,
                                                   const char* refusal, Submit&& submit) {
    MtpServeResult result;
    if (!request.max_tokens || !request.on_tokens || !accepted || request.prompt.size() >= context) {
        result.error = refusal;
        return result;
    }
    if (request.on_admitted) request.on_admitted();
    const auto start = std::chrono::steady_clock::now();
    auto decode_start = start;
    std::uint64_t position = request.prompt.size();
    result.final_state_position = submit([&](std::uint32_t token) {
        if (result.generated_tokens == 0) {
            decode_start = std::chrono::steady_clock::now();
            result.prompt_ms = std::chrono::duration<double, std::milli>(decode_start - start).count();
        }
        ++result.generated_tokens;
        const auto at = position++;  // the executor's position when it emits this token
        if (!request.on_tokens(std::span(&token, 1))) result.finish = "cancelled";
        else if (std::find(request.stop_tokens.begin(), request.stop_tokens.end(), token) != request.stop_tokens.end())
            result.finish = "stop";
        else if (at == context) result.finish = "context";
        return result.finish == "length" && result.generated_tokens < request.max_tokens;
    });
    result.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decode_start).count();
    return result;
}

inline MtpServeResult run_serial_target_http_request(SerialGreedyStepBackend& backend, const MtpServeRequest& request,
    std::uint64_t context, std::uint64_t vocab, const std::function<void()>& reset) {
    auto result = run_serial_http_request(request, !request.prompt.empty() && !request.stop_tokens.empty(), context,
        "serial target needs a prompt, a stop token and output budget within context", [&](const auto& emit) {
            serve::SerialTargetRows rows(backend, request.sampler.get(), request.constraint.get());
            reset();
            const SerialGreedyRequest generation{request.prompt, vocab, context, request.max_tokens, request.stop_tokens.front()};
            return serve::run_serial_target(rows, generation, [&](std::uint32_t token) {
                if (request.backend_probe) request.backend_probe->boundary(serve::BackendProof::work_completion);
                return emit(token);
            }, request.on_progress);
        });
    if (request.constraint) result.constraint = request.constraint->verdict(result.finish);
    return result;
}

inline MtpServeResult run_resident_http_request(qwen_resident::DecodePair& pair, const MtpServeRequest& request) {
    return run_serial_http_request(request, pair.accepts_prompt(request.prompt), pair.context(),
        "resident request exceeds context or has no output budget", [&](const auto& emit) {
            pair.request(request.prompt, emit);
            return pair.position();
        });
}

// --pair-mode=disaggregate on rank 0: the coordinator routes the prompt (paired prefill and handoff, or local), then
// decodes on this rank. `cached_rows` is the prefix-cache hit of the request (a hit is always local).
inline MtpServeResult run_disaggregate_http_request(pair::disaggregate::Coordinator& coordinator, const MtpServeRequest& request,
                                                    std::uint64_t cached_rows = 0) {
    return run_serial_http_request(request, coordinator.accepts(request.prompt), coordinator.limits().context,
        "disaggregate request exceeds context or has no output budget", [&](const auto& emit) {
            const auto outcome = coordinator.request(request.prompt, cached_rows, emit);
            std::fprintf(stderr, "qwen-disaggregate request route=%s reason=%s rows=%llu paired-rows=%llu generated=%llu\n",
                pair::disaggregate::route_name(outcome.route.route).data(), outcome.route.reason.c_str(),
                static_cast<unsigned long long>(outcome.route.rows),
                static_cast<unsigned long long>(outcome.route.paired_rows),
                static_cast<unsigned long long>(outcome.generated));
            return outcome.position;
        });
}

// rtx_import (--rtx-state-import): the /admin/rtx-import/* routes over these imports; null: no route.
// Dispatch keepalive of the single-request route: one request is live while `run` executes it (C1), so the shared
// request-lifecycle lease (strix/device/dispatch_keepalive_lifecycle.hpp, also the plain CLI's binding) is held for the
// request and released when it ends or throws. Session operations are control and take no lease.
inline MtpServeRunner keepalive_leased_runner(const MtpServeRunner& run, strix::device::DispatchKeepaliveLifecycle& keepalive) {
    return [&run, &keepalive](const MtpServeRequest& request) {
        if (!request.session_operation.empty()) return run(request);
        keepalive.live(1);
        try {
            auto result = run(request);
            keepalive.live(0);
            return result;
        } catch (...) {
            keepalive.live(0);
            throw;
        }
    };
}

inline MtpDecodeServe make_http_serve(const Options& options, std::string engine_description,
    std::shared_ptr<RtxStateImportRegistry> rtx_import = {},
    std::optional<StartupPreflight> startup = {}, serve::Json assets = {}, std::function<void()> before_listen = {},
    serve::DeploymentCallbacks deployment = {}, const serve::ServiceFactory::ServeScoped* scoped = nullptr,
    std::shared_ptr<const serve::BpeTokenizer> supplied_tokenizer = {},
    std::function<std::uint64_t(std::span<const std::uint32_t>)> cached_prefix_probe = {}) {
    return [&options, engine_description = std::move(engine_description), rtx_import, startup, assets, before_listen,
        deployment = std::move(deployment), scoped, supplied_tokenizer = std::move(supplied_tokenizer),
        cached_prefix_probe = std::move(cached_prefix_probe)]
        (const MtpServeRunner& run, bool selection_mtp_available) {
        if(options.cache_readiness_recheck) options.cache_readiness_recheck();
        const auto tokenizer = supplied_tokenizer ? supplied_tokenizer : serve::BpeTokenizer::load_gguf(options.model_path);
        serve::ApiConfig config;
        config.deployment = deployment;
        config.model_id = options.http_model_id;
        config.prefix_mark_block = options.prefix_cache_host_bytes ? 1U : 0U;
        config.http_slots = options.http_batch ? options.http_batch : 1U;
        config.default_max_tokens = options.http_default_max_tokens;
        config.api_key = read_http_api_key(options.http_api_key_file);
        config.sampling_policy = options.http_sampling_policy;
        config.infer_filter_temperature = true;
        config.responses = options.http_responses;
        config.capabilities = options.http_capabilities;
        config.capabilities_extra = [modes=session_modes_json(options), policy=cache_activation_json(options), &options](serve::Json& out) {
            out.set("profile", serve::parse_json(options.product_profile.json()));
            options.product_profile.moe_expansion.report(out);
            if (!serial_moe_http(options)) {
                out.set("mtp_history_copy",mtp_history_copy_policy(options));
                out.set("mtp_paged_lookup",mtp_paged_lookup_policy(options));
                out.set("mtp_burst_depth",mtp_burst_depth_policy(options));
                out.set("block_drafter_file",mtp_block_drafter_policy(options));
            }
            out.set("kv", serve::parse_json(options.kv.json()));
            qwen_rotary_capabilities(out);
            out.set("cache_policy",policy);
            prefix_cache_capabilities(out,options);
            moe_route_bf16_capabilities(out, options);
            add_prefill_capabilities(out);
            out.set("session_numerical_modes",modes);
        };
        config.stream_receipts = options.http_stream_receipts;
        config.sse_keepalive_seconds = options.http_sse_keepalive;
        config.sse_progress_seconds = options.http_sse_progress_interval;
        config.engine_progress = true;
        config.engine_description = engine_description;
        qwen::bind_http_session_support(config, options.session_management_requested, full_history_cache_sessions(options));
        bind_http_q8_decode_layout(config, options);
        if (serial_moe_http(options)) {
            config.validate_request = [validate = std::move(config.validate_request)](
                const serve::HttpRequest& request, const serve::Json& body) {
                if (validate) validate(request, body);
                for (const char* key : {"ngram_draft", "tool_draft", "draft_depth_max", "ngram_peers"})
                    if (const auto* v = body.find(key); v && !v->is_null() && !(v->is_bool() && !v->as_bool()))
                        throw serve::RequestFieldError(key, std::string(key) + " is unavailable on a serial MoE target");
            };
        }
        if (options.session_management_requested || options.prefix_cache_host_bytes) {
            if (options.session_management_requested) {
                MtpServeRequest stats; stats.session_operation="stats"; (void)run(stats);
            }
            config.state_cache_stats=[mirror=options.state_cache_stats,policy=cache_activation_json(options)] {
                auto out=serve::parse_json(mirror->read());out.set("cache_policy",policy);return out.dump();
            };
        }
        config.stop_tokens.push_back(tokenizer->eos_token());
        if (const auto end = tokenizer->find("<|endoftext|>"); end != UINT32_MAX) config.stop_tokens.push_back(end);
        if (options.eos_token) config.stop_tokens.push_back(*options.eos_token);
        std::sort(config.stop_tokens.begin(), config.stop_tokens.end());
        config.stop_tokens.erase(std::unique(config.stop_tokens.begin(), config.stop_tokens.end()), config.stop_tokens.end());
        HttpConstraintRequests constraints(tokenizer,options.http_selection_fast);
        config.engine_logprobs = options.http_logprobs;
        config.engine_logit_transforms = options.http_logit_transforms;
        config.engine_constraints = options.http_constraints && constraints.available(config.stop_tokens);
        config.engine_thinking_budget = options.http_thinking_budget && constraints.available(config.stop_tokens);
        config.enforce_anthropic_thinking_budget = options.http_anthropic_thinking_budget_enforce;
        config.constraint_execution_routes=selection_mtp_available?std::vector<std::string>{"mtp-host","serial-host"}:std::vector<std::string>{"serial-host"};
        config.engine_routes = [rtx_import, &run, enabled = options.session_management_requested](const serve::HttpRequest& request, serve::HttpResponseWriter& response) {
            if (handle_session_route(enabled, run, request, response)) return true;
            return rtx_import && handle_rtx_state_import_route(*rtx_import, request, response);
        };

        if (serve::serve_health_record_enabled())
            config.health_record = http_health_record(options, 1, startup, assets);
        serve::GenerationQueue queue(options.http_max_queue);
        if (!config.deployment.capacity_provider) config.deployment.capacity_provider = [&queue, kv = options.http_slot_kv_bytes] {
            const auto q = queue.snapshot();
            return serve::fixed_slot_capacity(1U, q.running, q.queued, kv);
        };
        serve::BackendProbeSlot probe([&] { queue.wake_control(); });
        const bool probing = config.health_record && config.health_record->backend_probe_enabled;
        if (probing) {
            queue.set_idle_control([&] { probe.boundary(serve::BackendProof::control_only); });
            config.health_provider = [&] { return probe.snapshot(); };
        }
        const auto keepalive = strix::device::open_hip_dispatch_keepalive();
        std::fprintf(stderr, "qwen http single: %s\n", keepalive->receipt().c_str());
        const MtpServeRunner leased_run = keepalive_leased_runner(run, *keepalive);
        MtpBridgeEngine bridge(leased_run, options.context_tokens, constraints, config.engine_constraints, config.engine_thinking_budget,
            selection_mtp_available, probing ? &probe : nullptr, options.product_profile,
            options.http_sampling_policy == "sample", options.mtp.sampler_options,
            serial_moe_http(options) ? std::nullopt : mtp_tool_frame_config(*tokenizer));
        ImagePromptEngine engine(bridge, {});
        // --vision: image_url content parts (shared media bridge on the Qwen adapter), one request at a time.
#if defined(STRIX_QWEN_VISION_SERVE)
        std::unique_ptr<qwen_vision::ServeVisionStack> vision_stack;
        if (!options.vision_projector.empty()) {
            if (!options.image_request_scope) throw std::invalid_argument("--vision: this serving route takes no image rows");
            vision_stack = qwen_vision::make_serve_vision_stack(options.vision_projector,
                [&tokenizer](const std::string& text) { return tokenizer->encode(text); }, options.image_hidden,
                config.vision.media.limits, options.image_tower_backend, true);
            config.vision.adapters = {vision_stack->bridge};
            // Cached image prefixes are keyed by content (vision::image_cache_key), never by virtual ids: an interner
            // epoch change withdraws nothing.
            config.vision.on_epoch = [](std::uint64_t) {};
            engine.set_scope(options.image_request_scope);
            std::fprintf(stderr, "vision: Qwen image input on (%s tower)\n", vision_stack->encoder->arithmetic());
        }
#else
        if (!options.vision_projector.empty()) throw std::invalid_argument("--vision: built without the Qwen vision serving libraries");
#endif
        // Serial native-control binding begin.
        serve::SerialSessionOwner owner(queue, engine);
        // Serial native-control binding end.
        auto rtx_prefill = bind_qwen_rtx_prefill(options, config, rtx_import, cached_prefix_probe);
        serve::ApiService api(config, tokenizer, queue, options.context_tokens, engine.supports_sampling());
        QwenHttpService service(options, api, owner.runtime(), bool(rtx_import), 0, [&] { return engine.failed(); },
            [rtx_prefill](const serve::HttpServerConfig& bound, std::uint16_t port) {
                if (rtx_prefill) rtx_prefill->set_default_handoff_origin(bound.bind_address, port, "/admin/rtx-import");
            },
            [rtx_prefill](const serve::HttpServerConfig& bound) {
                if (rtx_prefill) rtx_prefill->validate_handoff_for_bind(bound.bind_address, "/admin/rtx-import");
            });
        run_http_service(options, service, before_listen, scoped);
    };
}

// --http-serve --http-batch N: the same front end over the batched runner. The bridge thread admits
// queued requests into free slots between decode cycles (each prompt runs as a single request's would)
// and decodes every active request together; a request leaves when it ends, without stopping the others.
// By default a request with temperature > 0 samples (sampling-v1) with its own policy and seed.
inline void warm_up_batch_runner(MtpBatchRunner& runner, const Options& options) {
    const auto run = [&](const serve::StartupWarmupPlan& plan) {
        const auto warm = serve::run_startup_warmup_round(plan, runner.vocabulary(),
            [&](std::vector<std::uint32_t> prompt, std::uint32_t outputs, const auto& finish) {
                MtpBatchRequest request;
                request.cache_retention = serve::CacheRetention::no_store;
                request.prompt = std::move(prompt);
                request.max_tokens = outputs;
                request.ngram_draft = false;
                request.tool_draft = false;
                request.ngram_peers = false;
                request.on_tokens = [](std::span<const std::uint32_t>) { return true; };
                // The fixed failure text is reserved at admission: a warm-up request ends once, as a failure, even when
                // its own error text cannot be copied (allocation failure).
                request.on_finish = [finish, reserve=std::make_shared<std::string>(serve::unavailable_completion_receipt)](
                                        const MtpServeResult& result) {
                    std::string error;
                    try { error = serve::completion_error(result.execution_failed, result.error); }
                    catch (...) { error = std::move(*reserve); }
                    finish(std::move(error));
                };
                (void)runner.admit(std::move(request));
            },
            [&] { while (runner.prefilling()) runner.step_startup_prefill(); },
            [&] { while (runner.active()) runner.step(); });
        std::cerr << serve::startup_warmup_line("strix serve", plan, warm) << std::endl;
        return warm.failure.empty();
    };
    // The capability prompt route prefills its routed experts row by row (qwen prompt capability moe=serial-row-loop).
    // TODO(q4mtp-moe): once the grouped EXACT MoE prefill serves this route, drop this branch (full-tile warm-up again).
    const auto tile = capability_prompt_resolved(options)
        ? serve::plan_startup_warmup_serial_rows(serve::startup_warmup_enabled(), runner.tile_rows(), options.context_tokens)
        : serve::plan_startup_warmup(serve::startup_warmup_enabled(), runner.tile_rows(), options.context_tokens);
    if (run(tile) && tile.rows && runner.slots() > 1U)
        run(serve::plan_startup_cohort_warmup(serve::startup_cohort_warmup_enabled(), runner.slots(), options.context_tokens));
}

// --serve-route cohort: the batched slots served by the shared multi-request decoder (serve::CohortSession over
// HipMtpCohortBackend). The decoder schedules, admits and accepts; the runner's slots run the engine work. Sampled
// requests draw on the device as on the private route (the decoder's sampler bound to the slot, coupled acceptance,
// the engine's sampler options). Constrained greedy requests select as there too: the prompt's final row through the
// request's MtpConstraintRow, each window through the decoder's transaction over the same ConstraintSelection, run
// inside the cohort pass (HipMtpCohortBackend::bind_selection). copy_rows and window_rows belong to the private route.
inline void serve_http_cohort(const Options& options, MtpBatchRunner& runner,
    const std::shared_ptr<const serve::BpeTokenizer>& tokenizer, serve::GenerationQueue& queue, serve::ApiConfig config,
    bool samples, std::atomic<bool>& failed, const std::function<void()>& before_listen,
    const serve::ServiceFactory::ServeScoped* scoped, HttpConstraintRequests& constraints,
    const std::shared_ptr<RtxStateImportRegistry>& rtx_import,
    const std::function<std::uint64_t(std::span<const std::uint32_t>)>& cached_prefix_probe = {}) {
    // The startup sampling policy is the private route's: "sample" serves a temperature through the engine's device
    // sampler (HipMtpCohortBackend::bind_sampler), any other policy refuses it in the API as there.
    config.sampling_policy = options.http_sampling_policy;
    config.infer_filter_temperature = true;
    if (options.context_tokens > UINT32_MAX) throw std::invalid_argument("--serve-route cohort context exceeds uint32");
    // The decoder's lanes are the runner's slots: build the lazily grown ones up to the batch capacity first.
    if (!runner.prepare_admission_slots(runner.slots_capacity))
        std::fprintf(stderr, "http serve route cohort: %zu of %zu slots built\n", runner.slots(), runner.slots_capacity);
    // A constrained request's row selection by request id: filled by prepare, read by the backend at admission
    // (bind_selection), dropped when the request's stats are annotated with its verdict.
    struct ConstraintTable {
        std::mutex mutex;
        std::unordered_map<std::uint64_t, std::shared_ptr<MtpConstraintRow>> rows;
        std::shared_ptr<MtpConstraintRow> find(std::uint64_t id) {
            std::lock_guard<std::mutex> lock(mutex);
            const auto it = rows.find(id);
            return it == rows.end() ? nullptr : it->second;
        }
    };
    auto table = std::make_shared<ConstraintTable>();
    // An image request's prompt by request id (--vision): resolved and uploaded in prepare (deferred: entered only by
    // that lane's own prompt and below-boundary steps), bound at admission (bind_lane), dropped with its annotation.
    struct ImageTable {
        std::mutex mutex;
        std::unordered_map<std::uint64_t, std::shared_ptr<HipImagePrompt>> prompts;
        std::shared_ptr<HipImagePrompt> find(std::uint64_t id) {
            std::lock_guard<std::mutex> lock(mutex);
            const auto it = prompts.find(id);
            return it == prompts.end() ? nullptr : it->second;
        }
        void drop(std::uint64_t id) {
            std::lock_guard<std::mutex> lock(mutex);
            prompts.erase(id);
        }
    };
    auto images = std::make_shared<ImageTable>();
    const auto verify = HipMtpCohortBackend::resolve_verify_policy(options, runner.model_name(), runner.gpu_arch());
    const bool wide_verify = verify.wide_verify;
    // Keep the sidecar loaded in the plain A/B arm: the HIP HTTP route
    // requires it at startup even when no speculative row is requested.
    const bool drafts = !strix::envcfg::flag("STRIX_QWEN_FLASH_SPEC_OFF", false);
    const bool lane_spec = serve::bind_lane_spec_opt_in("STRIX_QWEN_LANE_SPEC",
        !drafts ? "drafts-disabled" : options.baseline ? "baseline-route" : nullptr);
    const auto tier = options.product_profile.profile;
    const std::string regime_mode(verify.mode);
    const std::string regime_costs_source(verify.costs_source);
    const auto& regimes = verify.regimes;
    HipMtpCohortBackend backend(runner, static_cast<std::uint32_t>(options.context_tokens), wide_verify,
                                [table](std::uint64_t id) { return table->find(id); }, lane_spec, regimes,
                                [images](std::uint64_t id) { return images->find(id); }, verify.plain_shared);
    backend.keep_configured_step(tier != profile::Name::fast && tier != profile::Name::turbo);
    // One decode loop: a lone live greedy lane runs the single-request command's cycle (mtp_native_cycle) on its
    // slot. STRIX_SERVE_NATIVE_CYCLE=0 or the baseline mode keeps the cohort pass for it.
    const bool native_cycle = drafts && !options.baseline && strix::envcfg::flag("STRIX_SERVE_NATIVE_CYCLE", true);
    backend.set_native_cycle(native_cycle);
    std::fprintf(stderr, "qwen serve native cycle %s (lone greedy lane = single-request cycle)\n", native_cycle ? "on" : "off");
    // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt runs its tiled run in the step where the
    // other lanes verify, instead of a pass of its own. Off: prompts never ride (the incumbent schedule). Set before
    // cohort_config: a co-forward prompt keeps its whole tiled run (no pieces beside decoding lanes).
    const auto phase = serve::co_forward_phase_program(options.product_profile.profile, {});
    backend.set_phase_program(phase);
    auto cohort = backend.cohort_config(drafts, lane_spec);
    cohort.speculation_floor = drafts && verify.speculation_floor;  // the model's served floor (FAST/TURBO)
    cohort.fixed_depth_rows = drafts ? verify.fixed_depth_rows : 0U;  // the model's fixed depth band (FAST/TURBO)
    cohort.forward_prompts = phase.enabled;
    serve::print_co_forward_receipt(stderr, "qwen-hip-mtp", phase, backend.forward_prompt_rows().phase_programs);
    // Whole prompts ready together run as the runner's prompt groups (prefill_group): the family's short limit is
    // the context (the runner bounds each segmented pass by its block owner). STRIX_SERVE_PREFILL_GROUP=0 runs alone.
    cohort.prompt_group = serve::PrefillGroupPolicy::from_env(
        [](const char* name) { const char* v = strix::envcfg::text(name); return std::string(v ? v : ""); },
        serve::PrefillGroupPolicy::Mode::automatic, static_cast<std::uint32_t>(options.context_tokens));
    if (!strix::envcfg::text("STRIX_SERVE_PREFILL_GROUP_ROWS"))
        cohort.prompt_group.max_rows = static_cast<std::uint32_t>(options.context_tokens);
    serve::CohortSessionHooks hooks;
    // A burst reaching the idle cohort starts as one prompt group (qflash_fix t12: requests land a few ms apart, and a
    // lone 416-row prompt pass costs ~1.1 s that the next request waited behind; 15 ms is <= 0.4 % of a C1 request).
    hooks.arrival_gather = std::chrono::milliseconds(15);
    hooks.validate = [vocab = runner.vocabulary()](const serve::GenerationJob& job) {
        if (job.copy_rows || job.window_rows)
            throw std::invalid_argument("--serve-route cohort: copy_rows and window_rows are unavailable");
        if (job.embeds && !job.prompt.empty()) return;  // virtual ids: the shared admission validated them on the table
        if (job.prompt.empty() || std::any_of(job.prompt.begin(), job.prompt.end(), [vocab](std::uint32_t id) { return id >= vocab; }))
            throw std::invalid_argument("invalid prompt token IDs");
    };
    // A sampled request's sampler has the options the private route's job sampler has (make_http_mtp_sampler: the
    // startup acceptance, coupled by default, and request identity), so a seed draws the same ids on both routes.
    hooks.prepare = [samples, &options, &constraints, table, images](const serve::GenerationJob& job, serve::CohortRequest& request) {
        if (job.embeds) {
            // An image request: vocabulary ids for the decoder, its image prompt for the lane (bind_lane).
            if (!batch_embed_rows(options)) throw std::invalid_argument("unsupported or invalid request field: embeds");
            ImageRequestPrompt image = options.image_request_scope(job.prompt, job.embeds, false);
            auto prompt = std::static_pointer_cast<HipImagePrompt>(std::move(image.prompt));
            if (!prompt || image.tokens.size() != job.prompt.size())
                throw std::invalid_argument("image request without its image prompt");
            request.prompt = std::move(image.tokens);
            request.traits = {HipMtpCohortBackend::kImageTrait};
            std::lock_guard<std::mutex> lock(images->mutex);
            images->prompts[request.id] = std::move(prompt);
        }
        if (job.constraint) {
            // greedy selections (response_format, thinking budget, logprobs, logit transforms) on the MTP window route
            if (job.sampling.temperature != 0.0)
                throw std::invalid_argument("--serve-route cohort: a constraint with a temperature is unavailable");
            auto row = constraints.make(job.constraint);
            request.selection = std::shared_ptr<MtpSelectionTransaction>(row->window_transaction());
            request.selection_reads_logits = false;
            std::lock_guard<std::mutex> lock(table->mutex);
            table->rows[request.id] = std::move(row);
            return;
        }
        if (job.sampling.temperature == 0.0 && !job.sampling.history) return;
        if (!samples) throw std::invalid_argument("temperature must be 0 when Qwen HTTP sampling is disabled");
        std::string error;
        if (!make_http_mtp_sampler(job.sampling, error, options)) throw std::invalid_argument(error);
        request.sampler_options = options.mtp.sampler_options;
    };
    hooks.withdraw = [table, images](std::uint64_t id) {
        images->drop(id);
        std::lock_guard<std::mutex> lock(table->mutex);
        table->rows.erase(id);
    };
    // Dispatch keepalive: the shared request-lifecycle lease (dispatch_keepalive_lifecycle.hpp, the plain CLI's and the
    // other served routes' binding) follows the session's live request count: held while exactly one request is live
    // (C1), released when the cohort grows or empties; never armed per step. STRIX_DISPATCH_KEEPALIVE_US=0 disables it.
    const auto keepalive = strix::device::open_hip_dispatch_keepalive();
    std::fprintf(stderr, "qwen http cohort route: %s\n", keepalive->receipt().c_str());
    hooks.live_requests = [lifecycle = keepalive.get()](std::size_t live) { lifecycle->live(live); };
    hooks.annotate = [table, images, &runner, state_import = bool(rtx_import), lifecycle = keepalive.get()](
                         const serve::GenerationJob&, const serve::CohortResult& result, serve::GenerationStats& stats) {
        // CohortSession collects the finished step before it can admit another request into this lane.
        images->drop(result.id);  // the lane holds it until its release
        // The keepalive lease as this request saw it (the session thread runs live_requests and annotate).
        stats.engine_extra.emplace_back("dispatch_keepalive", std::string("{\"enabled\":") +
            (lifecycle->enabled() ? "true" : "false") + ",\"armed\":" + (lifecycle->armed() ? "true" : "false") +
            ",\"leases\":" + std::to_string(lifecycle->leases_taken()) + "}");
        // The MTP request receipts of the lane (MtpBatchRunner::record_request_receipts at its release): the same
        // fields as the single route (QSA committed pool owner, paid drafts, chosen window rows, declines).
        if (result.lane != UINT32_MAX && result.error.empty()) append_mtp_pool_receipt(stats, runner.lane(result.lane).result);
        if (result.lane != UINT32_MAX && result.first_from_prefill && result.error.empty()) {
            const auto& receipt = runner.lane(result.lane).result;
            add_prefill_stats(stats, receipt);
            if (state_import || receipt.restored_tokens) stats.cached_tokens = receipt.restored_tokens;
            if (!receipt.cache_refusal.empty())
                stats.engine_extra.emplace_back("state_cache_refusal", serve::Json(receipt.cache_refusal).dump());
            if (!receipt.capture_refusal.empty())
                stats.engine_extra.emplace_back("state_cache_capture_refusal", serve::Json(receipt.capture_refusal).dump());
            if (state_import) {
                if (!receipt.rtx_import_json.empty()) stats.engine_extra.emplace_back("rtx_import", receipt.rtx_import_json);
            }
            if (!receipt.final_target_state_digest.empty()) {
                stats.engine_extra.emplace_back("final_state_position", std::to_string(receipt.final_state_position));
                stats.engine_extra.emplace_back("final_target_state_digest", serve::Json(receipt.final_target_state_digest).dump());
                if (!receipt.final_state_components.empty())
                    stats.engine_extra.emplace_back("final_state_components", receipt.final_state_components);
            }
        }
        std::shared_ptr<MtpConstraintRow> row;
        {
            std::lock_guard<std::mutex> lock(table->mutex);
            const auto it = table->rows.find(result.id);
            if (it == table->rows.end()) return;
            row = std::move(it->second);
            table->rows.erase(it);
        }
        stats.constraint = row->verdict(stats.finish);
    };
    hooks.constraints = config.engine_constraints;  // built in prepare, run in the cohort pass (bind_selection)
    hooks.thinking_budget = config.engine_thinking_budget;
    hooks.logprobs = config.engine_logprobs;
    hooks.logit_transforms = config.engine_logit_transforms;
    hooks.embed_rows = batch_embed_rows(options);
    serve::CohortSession session(queue, backend, std::move(cohort), std::move(hooks));
    // The session's generic API fields (configure_api) are the engine's here: the startup sampling policy, and the
    // selections as the private route advertises them (computed by the caller). No session routes on this route.
    const bool constraints_on = config.engine_constraints, thinking_on = config.engine_thinking_budget,
               logprobs_on = config.engine_logprobs, transforms_on = config.engine_logit_transforms;
    session.configure_api(config);
    config.sampling_policy = options.http_sampling_policy;
    config.infer_filter_temperature = true;
    config.engine_constraints = constraints_on;
    config.engine_thinking_budget = thinking_on;
    config.engine_logprobs = logprobs_on;
    config.engine_logit_transforms = transforms_on;
    config.engine_routes = {};
    if (rtx_import) config.engine_routes = [rtx_import](const serve::HttpRequest& request, serve::HttpResponseWriter& response) {
        return handle_rtx_state_import_route(*rtx_import, request, response);
    };
    const auto extra = config.capabilities_extra;
    const bool resident_runtime = drafts && spec::causal_resident_runtime_enabled();
    config.capabilities_extra = [extra, wide_verify, lane_spec, drafts, resident_runtime, regime_mode,
                                 regime_costs_source, regimes](serve::Json& out) {
        if (extra) extra(out);
        out.set("scheduler", "cohort");
        out.set("wide_verify", wide_verify);
        out.set("cohort_regimes", regime_mode);
        out.set("cohort_regimes_costs_source", regime_costs_source);
        out.set("cohort_regimes_selected", regimes.enabled());
        out.set("cohort_regimes_map", qwen::format_cohort_regime_summary(regimes));
        out.set("lane_speculation", lane_spec);
        out.set("resident_draft_runtime", resident_runtime);
        out.set("speculation", drafts);
    };
    auto rtx_prefill = bind_qwen_rtx_prefill(options, config, rtx_import, cached_prefix_probe);
    serve::ApiService api(config, tokenizer, queue, options.context_tokens, samples);
    QwenHttpService service(options, api, session.runtime(), bool(rtx_import), runner.slots(), [&] { return failed.load(); },
        [rtx_prefill](const serve::HttpServerConfig& bound, std::uint16_t port) {
            if (rtx_prefill) rtx_prefill->set_default_handoff_origin(bound.bind_address, port, "/admin/rtx-import");
        },
        [rtx_prefill](const serve::HttpServerConfig& bound) {
            if (rtx_prefill) rtx_prefill->validate_handoff_for_bind(bound.bind_address, "/admin/rtx-import");
        });
    const std::string regime_map = qwen::format_cohort_regime_summary(regimes);
    std::fprintf(stderr, "http serve route: cohort (shared multi-request decoder; --serve-route %s, wide_verify=%s, "
                         "cohort_regimes=%s, costs_source=%s, regimes=%s)\n",
                 std::string(options.serve_route).c_str(), wide_verify ? "on" : "off",
                 regime_mode.c_str(), regime_costs_source.c_str(), regime_map.c_str());
    run_http_service(options, service, before_listen, scoped);
}

inline MtpDecodeBatchServe make_http_batch_serve(const Options& options, std::string engine_description,
    std::optional<StartupPreflight> startup = {}, serve::Json assets = {},
    std::shared_ptr<const serve::BpeTokenizer> supplied_tokenizer = {}, std::function<void()> before_listen = {},
    serve::DeploymentCallbacks deployment = {}, const serve::ServiceFactory::ServeScoped* scoped = nullptr,
    std::shared_ptr<RtxStateImportRegistry> rtx_import = {},
    std::function<std::uint64_t(std::span<const std::uint32_t>)> cached_prefix_probe = {}) {
    return [&options, engine_description = std::move(engine_description), startup, assets,
        supplied_tokenizer = std::move(supplied_tokenizer), before_listen, deployment = std::move(deployment), scoped,
        rtx_import = std::move(rtx_import), cached_prefix_probe = std::move(cached_prefix_probe)](MtpBatchRunner& runner) {
        if(options.cache_readiness_recheck) options.cache_readiness_recheck();
        const auto tokenizer = supplied_tokenizer ? supplied_tokenizer : serve::BpeTokenizer::load_gguf(options.model_path);
        warm_up_batch_runner(runner, options);
        serve::ApiConfig config;
        config.model_id = options.http_model_id;
        config.prefix_mark_block = options.prefix_cache_host_bytes ? 1U : 0U;
        config.http_slots = options.http_batch ? options.http_batch : 1U;
        config.default_max_tokens = options.http_default_max_tokens;
        config.api_key = read_http_api_key(options.http_api_key_file);
        config.sampling_policy = options.http_sampling_policy;
        config.infer_filter_temperature = true;
        const bool samples = options.http_sampling_policy == "sample";
        config.responses = options.http_responses;
        config.capabilities = options.http_capabilities;
        auto cert=serve::Json::object();
        moe_route_bf16_capabilities(cert, options);
        prefix_batch_cert_capabilities(cert,options);
        cert.set("cache_policy",cache_activation_json(options));
        prefix_cache_capabilities(cert,options);
        cert.set("mtp_history_copy",mtp_history_copy_policy(options));
        config.capabilities_extra = [modes=session_modes_json(options), cert=std::move(cert), profile=options.product_profile](serve::Json& out) {
            out.set("profile", serve::parse_json(profile.json()));
            profile.moe_expansion.report(out);
            qwen_rotary_capabilities(out);
            add_prefill_capabilities(out);
            out.set("session_numerical_modes",modes);
            for(const auto& [key,value]:cert.as_object()) out.set(key,value);
        };
        config.stream_receipts = options.http_stream_receipts;
        config.sse_keepalive_seconds = options.http_sse_keepalive;
        config.sse_progress_seconds = options.http_sse_progress_interval;
        config.engine_progress = true;
        config.engine_description = engine_description;
        qwen::bind_http_session_support(config, options.session_management_requested, full_history_cache_sessions(options));
        bind_http_q8_decode_layout(config, options);
        if (options.session_management_requested || options.prefix_cache_host_bytes) {
            if (options.session_management_requested) {
                MtpServeRequest stats; stats.session_operation="stats"; (void)runner.session_run(stats);
            }
            config.state_cache_stats=[mirror=options.state_cache_stats,policy=cache_activation_json(options)] {
                auto out=serve::parse_json(mirror->read());out.set("cache_policy",policy);return out.dump();
            };
        }
        config.engine_routes = [&runner, rtx_import, enabled = options.session_management_requested](const serve::HttpRequest& request, serve::HttpResponseWriter& response) {
            if (handle_session_route(enabled, runner.session_run, request, response)) return true;
            return rtx_import && handle_rtx_state_import_route(*rtx_import, request, response);
        };
        config.stop_tokens.push_back(tokenizer->eos_token());
        if (const auto end = tokenizer->find("<|endoftext|>"); end != UINT32_MAX) config.stop_tokens.push_back(end);
        if (options.eos_token) config.stop_tokens.push_back(*options.eos_token);
        std::sort(config.stop_tokens.begin(), config.stop_tokens.end());
        config.stop_tokens.erase(std::unique(config.stop_tokens.begin(), config.stop_tokens.end()), config.stop_tokens.end());
        HttpConstraintRequests constraints(tokenizer,options.http_selection_fast);
        config.engine_logprobs = options.http_logprobs;
        config.engine_logit_transforms = options.http_logit_transforms;
        config.engine_constraints = runner.supports_constraints() && constraints.available(config.stop_tokens);
        config.engine_thinking_budget = runner.supports_thinking_budget() && constraints.available(config.stop_tokens);
        config.enforce_anthropic_thinking_budget = options.http_anthropic_thinking_budget_enforce;
        config.constraint_execution_routes=runner.constraint_execution_routes();
        if (samples) qwen::bind_http_sampled_fields(config);
        if (serve::serve_health_record_enabled())
            config.health_record = http_health_record(options, runner.slots(), startup, assets);
        // Strict tool-call frame proposals (batch default on, STRIX_BATCH_TOOL_DRAFT=0 off) need the template's frame tokens.
        if (const auto open = tokenizer->find("<tool_call>"), close = tokenizer->find("</tool_call>");
            open != UINT32_MAX && close != UINT32_MAX && open != close)
            runner.frame_tokens = {open, close};

        serve::GenerationQueue queue(options.http_max_queue);
        serve::BackendProbeSlot probe([&] { queue.wake_control(); });
        const bool probing = config.health_record && config.health_record->backend_probe_enabled;
        if (probing) {
            queue.set_idle_control([&] { probe.boundary(serve::BackendProof::control_only); });
            config.health_provider = [&] { return probe.snapshot(); };
        }
        config.deployment = deployment;
        if (!config.deployment.capacity_provider) config.deployment.capacity_provider = [&queue, &runner, kv = options.http_slot_kv_bytes] {
            const auto q = queue.snapshot();
            return serve::fixed_slot_capacity(runner.usable_slots(), q.running, q.queued, kv);
        };
        std::atomic<bool> failed{false};
        // --vision: image_url content parts on the batch route (per-slot image scopes, MtpBatchRunner) and on the
        // cohort route (per-lane image scopes, HipMtpCohortBackend).
#if defined(STRIX_QWEN_VISION_SERVE)
        std::unique_ptr<qwen_vision::ServeVisionStack> vision_stack;
        if (!options.vision_projector.empty()) {
            if (!options.image_request_scope) throw std::invalid_argument("--vision: this serving route takes no image rows");
            vision_stack = qwen_vision::make_serve_vision_stack(options.vision_projector,
                [&tokenizer](const std::string& text) { return tokenizer->encode(text); }, options.image_hidden,
                config.vision.media.limits, options.image_tower_backend, true);
            config.vision.adapters = {vision_stack->bridge};
            config.vision.on_epoch = [](std::uint64_t) {};  // content keys (vision::image_cache_key): nothing to withdraw
            std::fprintf(stderr, "vision: Qwen image input on the %s route (%s tower)\n",
                         serve_route_cohort(options) ? "cohort" : "batch", vision_stack->encoder->arithmetic());
        }
#else
        if (!options.vision_projector.empty()) throw std::invalid_argument("--vision: built without the Qwen vision serving libraries");
#endif
        if (serve_route_cohort(options)) {
            serve_http_cohort(options, runner, tokenizer, queue, std::move(config), samples, failed, before_listen, scoped,
                              constraints, rtx_import, cached_prefix_probe);
            return;
        }
        (void)serve::bind_lane_spec_opt_in("STRIX_QWEN_LANE_SPEC", "requires-shared-cohort-route");
        // Qwen native-control binding begin.
        serve::NativeBatchOwner::Native native;
        native.family = "Qwen";
        native.embed_rows = batch_embed_rows(options);
        const auto translate = [&](const serve::GenerationJob& job, serve::NativeBatchOwner::Callbacks callbacks,
                                   const MtpBatchRunner::AdmissionSink& submit) {
            MtpBatchRequest request;
            try {
                request.constraint = constraints.make(job.constraint);
            } catch (...) {
                serve::GenerationStats stats;
                stats.prompt_tokens = job.prompt.size();
                stats.finish = "execution_failure";
                stats.error_status = 500;
                std::string error = "engine failure";
                try { throw; }
                catch (const std::exception& e) { if (*e.what()) error = e.what(); }
                catch (...) {}
                callbacks.finish(std::move(stats), std::move(error));
                return;
            }
            request.cache_retention = job.cache_retention;
            request.cache_conversation = job.cache_conversation;
            request.prepared_prefix = std::static_pointer_cast<const PrefixLookupTicket>(std::move(callbacks.prepared_prefix));
            if (!job.embeds) request.prompt = job.prompt;
            else if (!bind_batch_image_request(options, job, request, callbacks)) return;
            request.stable_prefix = job.stable_prefix;
            request.ephemeral_prefix = job.ephemeral_prefix;
            request.prefix_intermediate_limit = job.prefix_intermediate_limit;
            request.message_starts = job.message_starts;
            request.max_tokens = job.max_tokens;
            request.stop_tokens = job.stop_tokens;
            request.on_tokens = callbacks.tokens;
            request.on_progress = callbacks.progress;
            request.cancelled = callbacks.cancelled;
            request.ngram_draft = job.ngram_draft;
            request.draft_depth_max = job.draft_depth_max;
            request.tool_draft = job.tool_draft;
            request.ngram_peers = job.ngram_peers;
            std::string sampling = job.constraint && job.constraint->transform.active() ? "greedy-logit-transform-v1" : "greedy";
            if (job.sampling.temperature != 0.0 || job.sampling.history) {
                std::string error;
                // Coupled acceptance, the command line's default too: a drafted row draws the same keyed target uniform as
                // a plain row, so a seed gives the same tokens whatever the cohort's draft schedule (exact in distribution).
                if (samples) request.sampler = make_http_mtp_sampler(job.sampling, error, options);
                else error = "temperature must be 0 when Qwen HTTP sampling is disabled";
                if (!request.sampler) {
                    serve::GenerationStats stats;
                    stats.error_status = 400;
                    callbacks.finish(std::move(stats), std::move(error));
                    return;
                }
                // The native runner excludes wide-copy, context and frame drafts for sampled slots.
                sampling = "sampling-v1";
            }
            const auto prompt_tokens = job.prompt.size();
            // Reserved now: a completion whose receipt cannot be built (allocation failure) still ends its ticket once,
            // as a failure, without allocating (serve::deliver_completion).
            auto reserve = std::make_shared<serve::ReservedCompletion<serve::GenerationStats>>();
            request.on_finish = [finish=callbacks.finish, prompt_tokens, sampling, sampler=request.sampler,
                                 profile=options.product_profile, reserve](const MtpServeResult& result) {
                serve::deliver_completion(*reserve, [&](serve::GenerationStats& stats, std::string& error) {
                    stats.engine_extra.emplace_back("profile", profile.json());
                    add_prefill_stats(stats, result);
                    stats.prompt_tokens = prompt_tokens;
                    stats.cached_tokens = result.restored_tokens;
                    stats.generated_tokens = result.generated_tokens;
                    stats.cycles = result.cycles;
                    stats.proposed = result.proposed;
                    stats.accepted = result.accepted;
                    append_mtp_pool_receipt(stats,result);
                    stats.prefill_ms = result.prompt_ms;
                    stats.decode_ms = result.decode_ms;
                    stats.ngram_rows = result.ngram_rows;
                    stats.ngram_accepted = result.ngram_accepted;
                    stats.tool_rows = result.tool_rows;
                    stats.tool_accepted = result.tool_accepted;
                    stats.source_shadow = result.source_shadow;
                    stats.source_scored = result.source_scored;
                    stats.source_right = result.source_right;
                    stats.frame_cycles = result.frame_cycles;
                    stats.frame_shadow = result.frame_shadow;
                    stats.constraint = result.constraint;
                    if (!result.cache_refusal.empty()) stats.engine_extra.emplace_back("state_cache_refusal", serve::Json(result.cache_refusal).dump());
                    if (!result.capture_refusal.empty())
                        stats.engine_extra.emplace_back("state_cache_capture_refusal", serve::Json(result.capture_refusal).dump());
                    if (!result.rtx_import_json.empty()) stats.engine_extra.emplace_back("rtx_import", result.rtx_import_json);
                    stats.engine_extra.push_back({"batch_service","{"+batch_service_receipt(result.service)+"}"});
                    stats.engine_extra.push_back({"shared_execution",result.shared_execution.json()});
                    if(!result.final_state_digest.empty()) {
                        stats.engine_extra.push_back({"final_state_digest","\""+result.final_state_digest+"\""});
                        if(!result.final_target_state_digest.empty())
                            stats.engine_extra.push_back({"final_target_state_digest","\""+result.final_target_state_digest+"\""});
                        if(!result.final_state_components.empty()) stats.engine_extra.push_back({"final_state_components",result.final_state_components});
                        stats.engine_extra.push_back({"final_state_position",std::to_string(result.final_state_position)});
                    }
                    if(!result.prompt_state_digest.empty()) stats.engine_extra.push_back({"prompt_state_digest","\""+result.prompt_state_digest+"\""});
                    stats.finish = result.finish;
                    stats.sampling = sampling;
                    if (sampler && sampler->rng_digest())
                        stats.engine_extra.emplace_back("sampling_receipt", serve::job_sampling_receipt(*sampler));
                    if (result.finish == "execution_failure") stats.error_status = 500;
                    // A runner-marked failure is never a success, even when its message could not be formatted.
                    error = serve::completion_error(stats, result.execution_failed, result.error);
                }, finish);
            };
            callbacks.before_submit();
            submit(std::move(request));
        };
        if (options.http_build_slots_at_admission) {
            native.prepare_admission_slots = [&](std::uint64_t pending) { return runner.prepare_admission_slots(pending); };
            std::fputs("http slot growth: admission\n", stderr);
        } else {
            native.add_slot = [&](bool queued) { runner.add_slot(queued); };
        }
        native.active = [&] { return runner.active(); };
        native.has_free_slot = [&] { return runner.http_can_admit(); };
        native.submit = [&](const serve::GenerationJob& job, serve::NativeBatchOwner::Callbacks callbacks) {
            translate(job, std::move(callbacks), [&](MtpBatchRequest request) { runner.admit(std::move(request)); });
        };
        native.service_admission = [&](std::function<std::size_t()> queued, serve::NativeBatchOwner::Pump pump) {
            if (!pump) { runner.set_service_admission({}, {}); return; }
            runner.set_service_admission(std::move(queued), [&, pump=std::move(pump)](
                const MtpBatchRunner::AdmissionSink& prepare, const std::function<bool()>& can_prepare) {
                pump([&](const serve::GenerationJob& job, serve::NativeBatchOwner::Callbacks callbacks) {
                    translate(job, std::move(callbacks), prepare);
                }, can_prepare);
            });
        };
        // Dispatch keepalive: the shared request-lifecycle lease is HELD while exactly one request is live (C1) and
        // dropped when the cohort grows or empties; it is never armed per step (per-step arming measured -8 % at C1).
        const auto keepalive = strix::device::open_hip_dispatch_keepalive();
        std::fprintf(stderr, "qwen http cohort: %s\n", keepalive->receipt().c_str());
        native.step = [&] {
            const auto generation = probing ? probe.pending_generation() : 0;
            bool completed = false;
            keepalive->live(runner.active());
            try {
                if (generation) completed = runner.step<true>();
                else runner.step();
            } catch (...) {
                runner.recover_http_step(std::current_exception());
            }
            keepalive->live(runner.active());
            if (completed) probe.complete(generation, serve::BackendProof::work_completion);
        };
        bool named_engine_failed = false;
        native.named = [&](serve::GenerationJob& job) {
            named_engine_failed = false;
            if (!runner.http_named_available()) {
                serve::GenerationStats stats;
                stats.finish = "execution_failure";
                stats.error_status = 500;
                throw serve::GenerationRequestError(std::move(stats), "no healthy MTP session slot is available");
            }
            MtpBridgeEngine engine(runner.session_run, options.context_tokens, constraints, false, false, false,
                probing ? &probe : nullptr, options.product_profile);
            // A named image turn runs here, on the bridge thread, between batch jobs: its hooks open on this thread.
            try { return generate_named_job(engine, options, job); }
            catch (...) { named_engine_failed = engine.failed(); throw; }
        };
        native.named_failed = [&] { return named_engine_failed; };
        native.fail_requests = [&](const std::string& error) { runner.fail_requests(error); };
        native.abandon = [&] { runner.abandon(); };
        native.failed = [&] { failed.store(true); if (probing) probe.fail(); };
        native.stop_requested = [&] { return http_serve_stop_requested().load(); };
        native.session_mutex = runner.session_mutex;
        native.queue_protection = runner.queue_protection_binding();
        const auto capacity = std::max(runner.slots(), runner.slots_capacity);
        if (capacity > UINT32_MAX) throw std::invalid_argument("Qwen owner slot capacity overflow");
        serve::NativeBatchOwner owner(queue, options.context_tokens, static_cast<std::uint32_t>(capacity), std::move(native));
        // Qwen native-control binding end.
        auto rtx_prefill = bind_qwen_rtx_prefill(options, config, rtx_import, cached_prefix_probe);
        serve::ApiService api(config, tokenizer, queue, options.context_tokens, samples);
        QwenHttpService service(options, api, owner.runtime(), bool(rtx_import), runner.slots(), [&] { return failed.load(); },
            [rtx_prefill](const serve::HttpServerConfig& bound, std::uint16_t port) {
                if (rtx_prefill) rtx_prefill->set_default_handoff_origin(bound.bind_address, port, "/admin/rtx-import");
            },
            [rtx_prefill](const serve::HttpServerConfig& bound) {
                if (rtx_prefill) rtx_prefill->validate_handoff_for_bind(bound.bind_address, "/admin/rtx-import");
            });
        run_http_service(options, service, before_listen, scoped);
    };
}

}  // namespace strix::decode_cli
