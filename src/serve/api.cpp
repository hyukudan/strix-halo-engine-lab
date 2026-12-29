#include "thinking_loop_guard.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/media_http_options.hpp"
#include "strix/serve/dashboard_html.hpp"
#include "strix/serve/dashboard_bench_js.hpp"
#include "strix/serve/remote_planner.hpp"
#include "strix/serve/skeleton_orchestrator.hpp"
#include <thread>
#include "strix/dist/transport.hpp"
#include "strix/serve/secure_equal.hpp"
#include "strix/levers.hpp"
#include "strix/env_flags.hpp"

#include <condition_variable>

#include "strix/serve/chat_template.hpp"
#include "strix/serve/tool_call_stream.hpp"
#include "strix/serve/message_starts.hpp"
#include "strix/serve/prefix_mark_options.hpp"
#include "strix/serve/prefix_route_hash.hpp"
#include "strix/serve/constraint_selection.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/power/sampler.hpp"
#include "strix/moe/route_file.hpp"
#include "strix/route_receipt.hpp"
#include "strix/serve/json_constraint.hpp"
#include "strix/serve/media.hpp"
#include "strix/serve/ollama.hpp"
#include "strix/serve/request_fields.hpp"
#include "strix/serve/repetition_guard.hpp"
#include "strix/serve/session_api.hpp"
#include "strix/serve/token_memo.hpp"
#include "strix/serve/abliteration.hpp"
#include "strix/token_sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <set>

namespace strix::serve {
std::optional<double> serial_temperature_override(const TokenSamplingPolicy& policy, bool explicit_temperature) {
    if (explicit_temperature || (policy.temperature != 0.0F &&
        policy.temperature != omitted_token_sampling_temperature(policy.top_k, policy.top_p, policy.min_p)))
        return policy.temperature;
    return {};
}
void configure_serial_sampling(ApiConfig& config, const TokenSamplingPolicy& policy, bool explicit_temperature) {
    config.infer_filter_temperature = true;
    config.float_sampling_parameters = true;
    config.maximum_temperature = kMaxSamplingTemperature;
    config.maximum_seed = UINT64_MAX;
    config.default_temperature = serial_temperature_override(policy, explicit_temperature);
    config.default_top_p = policy.top_p;
    config.default_top_k = policy.top_k;
    config.default_min_p = policy.min_p;
    config.default_seed = policy.seed;
}
namespace {

using Headers = std::vector<std::pair<std::string, std::string>>;

void set_declined_levers(Json& output, const std::vector<profile::Decline>& declined) {
    if (declined.empty()) return;
    auto rows = parse_json(profile::declines_json(declined));
    output.set("declined_levers", rows);
    output.set("declined", std::move(rows));
}

class ApiError : public std::runtime_error {
public:
    ApiError(int status, std::string type, const std::string& message, std::string param = {}, std::string code = {}, std::string keyword = {}, std::string retry_after = {})
        : std::runtime_error(message), status_(status), type_(std::move(type)), param_(std::move(param)), code_(std::move(code)), keyword_(std::move(keyword)), retry_after_(std::move(retry_after)) {}
    Json strix;
    const std::string& code() const { return code_; }
    const std::string& keyword() const { return keyword_; }
    const std::string& retry_after() const { return retry_after_; }
    int status() const { return status_; }
    const std::string& type() const { return type_; }
    const std::string& param() const { return param_; }
private:
    int status_;
    std::string type_, param_, code_, keyword_, retry_after_;
};

std::string random_id(std::string_view prefix) {
    static std::mutex mutex;
    static std::mt19937_64 rng{std::random_device{}()};
    const std::lock_guard lock(mutex);
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%016llx%08llx", static_cast<unsigned long long>(rng()),
        static_cast<unsigned long long>(rng() & 0xffffffffULL));
    return std::string(prefix) + buffer;
}
// A fresh seed for a sampled request that named none: in the request field's range [0, INT64_MAX].
std::uint64_t fresh_request_seed() {
    static std::mutex mutex;
    static std::mt19937_64 rng{std::random_device{}()};
    const std::lock_guard lock(mutex);
    return rng() & static_cast<std::uint64_t>(INT64_MAX);
}
std::int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}
// Valid UTF-8 for JSON output: invalid bytes become U+FFFD.
std::string sanitize_utf8(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const auto b0 = static_cast<unsigned char>(text[i]);
        std::size_t n = b0 < 0x80U ? 1U : (b0 >= 0xC2U && b0 <= 0xDFU) ? 2U : (b0 >= 0xE0U && b0 <= 0xEFU) ? 3U : (b0 >= 0xF0U && b0 <= 0xF4U) ? 4U : 0U;
        bool valid = n && i + n <= text.size();
        for (std::size_t k = 1; valid && k < n; ++k) valid = (static_cast<unsigned char>(text[i + k]) & 0xC0U) == 0x80U;
        if (valid && n == 3U) {
            const auto b1 = static_cast<unsigned char>(text[i + 1U]);
            if ((b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 >= 0xA0U)) valid = false;
        }
        if (valid && n == 4U) {
            const auto b1 = static_cast<unsigned char>(text[i + 1U]);
            if ((b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 >= 0x90U)) valid = false;
        }
        if (valid) { out.append(text.substr(i, n)); i += n; }
        else { out += "\xEF\xBF\xBD"; ++i; }
    }
    return out;
}

// Holds back the tail that could still become a stop string; reports the first match.
class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto& s : stops_) hold_ = std::max(hold_, s.empty() ? 0U : s.size() - 1U);
    }
    std::string push(std::string_view text) {
        if (matched_) return {};
        buffer_.append(text);
        std::size_t first = std::string::npos;
        for (const auto& s : stops_) {
            if (s.empty()) continue;
            const auto at = buffer_.find(s);
            if (at != std::string::npos && at < first) { first = at; match_ = s; }
        }
        if (first != std::string::npos) {
            matched_ = true;
            auto out = buffer_.substr(0, first);
            buffer_.clear();
            return out;
        }
        if (buffer_.size() <= hold_) return {};
        // Never cut a UTF-8 sequence: move the cut back to a character start.
        auto cut = buffer_.size() - hold_;
        while (cut > 0 && cut < buffer_.size() && (static_cast<unsigned char>(buffer_[cut]) & 0xC0U) == 0x80U) --cut;
        auto out = buffer_.substr(0, cut);
        buffer_.erase(0, cut);
        return out;
    }
    std::string finish() { auto out = matched_ ? std::string{} : buffer_; buffer_.clear(); return out; }
    bool matched() const { return matched_; }
    const std::string& match() const { return match_; }
private:
    std::vector<std::string> stops_;
    std::size_t hold_ = 0;
    std::string buffer_, match_;
    bool matched_ = false;
};

// The ticket owns the complete text for the final parse. Keep a second tool suffix only when
// the chat wire consumes it while generation is in progress.
class ChatSplitter {
public:
    ChatSplitter(bool thinking, std::string_view reasoning_end, std::string_view tool_marker, bool keep_tools = false)
        : phase_(thinking ? Phase::reasoning : Phase::content), reasoning_end_(reasoning_end), tool_marker_(tool_marker),
          keep_tools_(keep_tools) {}
    struct Delta { bool reasoning; std::string text; Json tool_calls = {}; };
    std::vector<Delta> push(std::string_view text) {
        std::vector<Delta> out;
        if (phase_ == Phase::tools) {
            if (keep_tools_) buffer_.append(text);
            return out;
        }
        buffer_.append(text);
        for (bool progress = true; progress;) {
            progress = false;
            if (phase_ == Phase::reasoning) {
                if (reasoning_leading_) {
                    const auto first = buffer_.find_first_not_of(" \t\r\n");
                    if (first == std::string::npos) { buffer_.clear(); break; }
                    buffer_.erase(0, first);
                    reasoning_leading_ = false;
                }
                const auto end = buffer_.find(reasoning_end_);
                if (end != std::string::npos) {
                    auto before = buffer_.substr(0, end);
                    const auto last = before.find_last_not_of(" \t\r\n");
                    before.erase(last == std::string::npos ? 0U : last + 1U);
                    emit(out, true, before);
                    buffer_.erase(0, end + reasoning_end_.size());
                    phase_ = Phase::content;
                    leading_ = true;
                    progress = true;
                } else hold_tail(out, true, reasoning_end_.size() - 1U);
            } else if (phase_ == Phase::content) {
                if (leading_) {
                    const auto first = buffer_.find_first_not_of(" \t\r\n");
                    if (first == std::string::npos) { buffer_.clear(); break; }
                    buffer_.erase(0, first);
                    leading_ = false;
                }
                const auto call = buffer_.find(tool_marker_);
                if (call != std::string::npos) {
                    auto before = buffer_.substr(0, call);
                    const auto last = before.find_last_not_of(" \t\r\n");
                    before.erase(last == std::string::npos ? 0U : last + 1U);
                    emit(out, false, before);
                    if (keep_tools_) buffer_.erase(0, call);
                    else buffer_.clear();
                    phase_ = Phase::tools;
                } else hold_tail(out, false, tool_marker_.size() - 1U);
            }
        }
        return out;
    }
    std::vector<Delta> finish() {
        std::vector<Delta> out;
        if (phase_ == Phase::reasoning) {
            const auto last = buffer_.find_last_not_of(" \t\r\n");
            emit(out, true, last == std::string::npos ? std::string{} : buffer_.substr(0, last + 1U));
            buffer_.clear();
        }
        else if (phase_ == Phase::content) {
            const auto last = buffer_.find_last_not_of(" \t\r\n");
            emit(out, false, last == std::string::npos ? std::string{} : buffer_.substr(0, last + 1U));
            buffer_.clear();
        }
        return out;
    }
    bool saw_tools() const { return phase_ == Phase::tools; }
    std::string_view tool_text() const { return saw_tools() ? std::string_view(buffer_) : std::string_view{}; }
private:
    enum class Phase { reasoning, content, tools };
    void emit(std::vector<Delta>& out, bool reasoning, const std::string& text) {
        if (!text.empty()) out.push_back({reasoning, text});
    }
    void emit_cut(std::vector<Delta>& out, bool reasoning, std::size_t cut) {
        while (cut > 0 && cut < buffer_.size() && (static_cast<unsigned char>(buffer_[cut]) & 0xC0U) == 0x80U) --cut;
        if (!cut) return;
        emit(out, reasoning, buffer_.substr(0, cut));
        buffer_.erase(0, cut);
    }
    // Emits all but a possible partial marker (`hold` bytes) and the trailing whitespace, which is
    // stripped if the block ends there (as the final parse strips it).
    void hold_tail(std::vector<Delta>& out, bool reasoning, std::size_t hold) {
        if (buffer_.size() <= hold) return;
        // Whitespace immediately before a partial marker can still be trimmed by the parser.
        const auto last = buffer_.find_last_not_of(" \t\r\n", buffer_.size() - hold - 1U);
        if (last != std::string::npos) emit_cut(out, reasoning, last + 1U);
    }
    Phase phase_;
    std::string_view reasoning_end_;  // borrowed from the service config
    std::string tool_marker_;
    bool keep_tools_;
    std::string buffer_;
    bool leading_ = false, reasoning_leading_ = true;
};

// C1: an inbound X-Request-Id is used when it has 8-64 characters of [A-Za-z0-9._-]; anything else is ignored.
bool valid_request_id(std::string_view id) {
    if (id.size() < 8U || id.size() > 64U) return false;
    for (const char c : id)
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-')) return false;
    return true;
}
// The accepted X-Request-Id of the request this connection thread is handling (ApiService::handle sets and clears it;
// the ring record of the request is written on the same thread).
thread_local std::string current_request_id;
// A per-request context bound below the served context (Ollama options.num_ctx), set for the duration of the
// handler call on the request thread; 0 = the served context. It only tightens max_tokens / the prompt fit.
thread_local std::uint64_t request_context_ceiling = 0;

// "detail=1" among the &-separated items of a query string.
bool detail_requested(std::string_view query, bool allow_true = false) {
    for (std::size_t at = 0; at <= query.size();) {
        const auto end = std::min(query.find('&', at), query.size());
        if (query.substr(at, end - at) == "detail=1" || (allow_true && query.substr(at,end-at)=="detail=true")) return true;
        at = end + 1U;
    }
    return false;
}
// A label value of the metrics text exposition format.
std::string label_value(std::string_view text) {
    std::string out;
    for (const char c : text) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}
// {"buckets": [{"le": bound, "count": cumulative}, ..., {"le": "+Inf", "count": count}], "sum", "count"}
template <std::size_t N>
Json histogram_json(const ObserveHistogram<N>& h, const std::array<double, N>& bounds) {
    Json buckets = Json::array();
    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < N; ++i) {
        cumulative += h.counts[i];
        Json b = Json::object();
        b.set("le", Json(bounds[i])); b.set("count", Json(cumulative));
        buckets.push(std::move(b));
    }
    Json inf = Json::object();
    inf.set("le", Json("+Inf")); inf.set("count", Json(h.count));
    buckets.push(std::move(inf));
    Json out = Json::object();
    out.set("buckets", std::move(buckets));
    out.set("sum", Json(h.sum));
    out.set("count", Json(h.count));
    return out;
}
template <std::size_t N>
void histogram_text(std::ostringstream& m, const char* name, const char* help, const ObserveHistogram<N>& h, const std::array<double, N>& bounds) {
    m << "# HELP " << name << ' ' << help << "\n# TYPE " << name << " histogram\n";
    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < N; ++i) {
        cumulative += h.counts[i];
        char le[32];
        std::snprintf(le, sizeof(le), "%g", bounds[i]);  // the bound as written (the stream prints round-trip digits)
        m << name << "_bucket{le=\"" << le << "\"} " << cumulative << '\n';
    }
    m << name << "_bucket{le=\"+Inf\"} " << h.count << '\n' << name << "_sum " << h.sum << '\n' << name << "_count " << h.count << '\n';
}

struct RecentRequest {
    RecentRequest() = default;
    RecentRequest(std::string i, std::string r, std::string s, std::int64_t t)
        : id(std::move(i)), route(std::move(r)), status(std::move(s)), time(t) {}
    std::string id, route, status; // status: done | cancelled | error
    std::int64_t time = 0;
    std::uint64_t prompt = 0, cached = 0, output = 0, cycles = 0, accepted = 0, proposed = 0;
    double queue_ms = 0, prefill_ms = 0, decode_ms = 0;
    std::string stop_reason;
    // armed: an observed request (submitted after arming: its measurements are complete); its first token as the
    // engine reported it; C8 imported tokens (kept for every record: the prefill rate excludes them; a status field only
    // when observed); the response body's id when an inbound X-Request-Id names the record
    bool armed = false;
    std::optional<double> first_token_ms;
    std::optional<double> ttft_ms;
    std::uint64_t imported = 0;
    std::string response_id;
    std::string power;  // strix-power-receipt-v1 of the request (empty: no readable power source)
};

std::vector<std::string> stop_strings(const Json* stop) {
    std::vector<std::string> out;
    if (!stop || stop->is_null()) return out;
    if (stop->is_string()) { out.push_back(stop->as_string()); return out; }
    if (!stop->is_array()) throw ApiError(400, "invalid_request_error", "stop must be a string or an array of strings", "stop");
    for (const auto& s : stop->as_array()) {
        if (!s.is_string()) throw ApiError(400, "invalid_request_error", "stop must be a string or an array of strings", "stop");
        if (!s.as_string().empty()) out.push_back(s.as_string());
    }
    if (out.size() > 16U) throw ApiError(400, "invalid_request_error", "at most 16 stop strings", "stop");
    return out;
}

bool bool_or(const Json& body, std::string_view key, bool fallback) {
    const auto* value = body.find(key);
    if (!value || value->is_null()) return fallback;
    if (!value->is_bool()) throw ApiError(400, "invalid_request_error", std::string(key) + " must be a boolean", std::string(key));
    return value->as_bool();
}

SteeringRequest parse_steering_request(const Json& body, bool sidecar_loaded) {
    SteeringRequest req;
    bool has_scale = false;
    if (const auto* ablit = body.find("abliterate"); ablit && !ablit->is_null()) {
        if (!ablit->is_bool())
            throw ApiError(400, "invalid_request_error", "abliterate must be a boolean", "abliterate");
        req.enabled = ablit->as_bool();
    }
    if (const auto* scale = body.find("steering_scale"); scale && !scale->is_null()) {
        if (!scale->is_number())
            throw ApiError(400, "invalid_request_error", "steering_scale must be a finite number in [0.0, 1.0]", "steering_scale");
        const double v = scale->as_double();
        if (!std::isfinite(v) || v < 0.0 || v > 1.0)
            throw ApiError(400, "invalid_request_error", "steering_scale must be a finite number in [0.0, 1.0]", "steering_scale");
        req.scale = static_cast<float>(v);
        has_scale = true;
    }
    try {
        req.validate(sidecar_loaded);
    } catch (const std::invalid_argument& e) {
        const std::string param = (req.enabled && !sidecar_loaded) ? "abliterate" : "steering_scale";
        throw ApiError(400, "invalid_request_error", e.what(), param);
    }
    if (has_scale && !sidecar_loaded && req.scale > 0.0f) {
        throw ApiError(400, "invalid_request_error", "steering_scale requested but no steering sidecar is loaded", "steering_scale");
    }
    return req;
}

}  // namespace

namespace {
// A connection and all of its tickets have one shared lifetime, including an
// early SSE header/write failure. Never leave an accepted ticket undrained.
struct ApiConnection {
    std::mutex mutex;
    HttpResponseWriter* writer;
    bool gone() { std::lock_guard lock(mutex); return !writer || writer->client_gone(); }
};
struct ApiRequestScope;
thread_local ApiRequestScope* api_request_scope = nullptr;
// Media of the request this thread serves. Empty items: the request is text and nothing below runs.
struct ApiMediaKind {
    std::shared_ptr<ApiMediaAdapter> adapter;
    std::string kind;
    std::uint32_t placeholder = 0;
};
struct ApiMediaState {
    std::vector<media::MediaItem> items;
    std::vector<const ApiMediaKind*> kinds;     // per item, in the order the canonical parts were met
    std::shared_ptr<const session::EmbedTable> table;
    Json body, receipts, listing;               // rewritten request; strix.<name> members; /tokenize entries
    std::vector<std::uint32_t> real;            // the prompt with each virtual id replaced by its real token id
};
thread_local ApiMediaState* api_media = nullptr;
struct ApiMediaGuard {
    ApiMediaState state;
    ApiMediaState* previous = api_media;
    ApiMediaGuard() { api_media = &state; }
    ~ApiMediaGuard() { api_media = previous; }
    ApiMediaGuard(const ApiMediaGuard&) = delete;
    ApiMediaGuard& operator=(const ApiMediaGuard&) = delete;
};
struct ApiRequestScope {
    const HttpRequest& request;
    std::shared_ptr<ApiConnection> connection;
    std::shared_ptr<GenerationTicket> ticket; // one external generation per request
    std::shared_ptr<SamplingHistory> thinking_guard;
    std::shared_ptr<GenerationContext> skeleton_context;
    std::jthread skeleton_worker;
    std::string skeleton_requested, skeleton_decline;
    ClusterLease cluster_lease;
    ApiRequestScope* previous;
    ApiRequestObservation observation;
    bool attempted = false, terminal_taken = false;
    RepetitionMode loop_guard = RepetitionMode::off;
    bool structured_output = false;
    const ApiConfig& config;
    ::strix::route::Totals route_start = ::strix::route::enabled() ? ::strix::route::snapshot() : ::strix::route::Totals{};  // shared route receipt: request window
    void terminal() {
        if (!ticket || terminal_taken) return;
        terminal_taken = true;
        observation.stats = ticket->stats();
        observation.error = ticket->error();
        observation.observed = ticket->observed();
        if (config.terminal_data) observation.terminal = config.terminal_data(*ticket);
    }
    ApiRequestScope(const HttpRequest& r, HttpResponseWriter& w, const ApiConfig& c) : request(r),
        connection(std::make_shared<ApiConnection>()), previous(api_request_scope), config(c) {
        connection->writer = &w; api_request_scope = this;
    }
    ~ApiRequestScope() {
        { std::lock_guard lock(connection->mutex); connection->writer = nullptr; }
        if (ticket) {
            bool done = false;
            (void)ticket->wait(std::chrono::milliseconds(0), done, false);
            if (!done) {
                ticket->cancel();
                while (!done) (void)ticket->wait(std::chrono::milliseconds(200), done, false);
            }
        }
        try {
            terminal();
            if (attempted && config.request_finished) config.request_finished(observation);
        } catch (...) { /* Cleanup must never unwind through a response destructor. */ }
        api_request_scope = previous;
    }
};
class ApiResponse final : public HttpResponseWriter {
public:
    ApiResponse(HttpResponseWriter& writer, ApiRequestScope& scope) : writer_(writer), scope_(scope) {}
    void send(int status, std::string_view type, std::string_view body, const Headers& headers = {}) override {
        writer_.send(status, type, body, headers);
    }
    bool begin_stream(int status, std::string_view type, const Headers& headers = {}) override {
        // Even a throwing writer may already have sent SSE headers. Let the server close that connection.
        stream_started_ = true;
        const bool ok = writer_.begin_stream(status, type, headers);
        if (!ok) scope_.observation.delivered = false;
        return ok;
    }
    bool write(std::string_view bytes) override {
        if (!scope_.observation.delivered) return false;
        const bool ok = writer_.write(bytes);
        if (!ok) scope_.observation.delivered = false;
        return ok;
    }
    void end_stream() override { if (scope_.observation.delivered) writer_.end_stream(); }
    bool client_gone() const override { return writer_.client_gone(); }
    bool stream_started() const noexcept { return stream_started_; }
    void add_response_header(std::string name, std::string value) override {
        writer_.add_response_header(std::move(name), std::move(value));
    }
private:
    HttpResponseWriter& writer_;
    ApiRequestScope& scope_;
    bool stream_started_ = false;
};
template<class F> decltype(auto) family_call(F&& f, bool legacy_errors = false) {
    try { return f(); }
    catch (const ApiRouteError& e) { throw ApiError(e.status, e.status >= 500 ? "server_error" : "invalid_request_error", e.what()); }
    catch (const RequestFieldError& e) { if (legacy_errors) throw; throw ApiError(400, "invalid_request_error", e.what(), e.param); }
    catch (const JsonError& e) { if (legacy_errors) throw; throw ApiError(400, "invalid_request_error", e.what()); }
    catch (const std::invalid_argument& e) { if (legacy_errors) throw; throw ApiError(400, "invalid_request_error", e.what()); }
}
} // namespace

struct ApiService::Impl {
    ApiConfig config;
    const bool tool_deltas_requested = envcfg::parse_flag(levers::raw("STRIX_SERVE_TOOL_DELTAS"), false, EnvFlagMatch::exact);
    const bool tool_deltas_eligible = tool_deltas_requested && !config.output_parser &&
        config.tool_call_marker == ToolCallStream::marker && !config.compact_chat_envelope && !config.timed_completion_envelope;
    std::shared_ptr<const ApiTokenizer> tokenizer;
    // Prompt ids of recent chat turns: a turn that resends its history encodes only the new tail (exactly the
    // tokenizer's ids; STRIX_SERVE_TOKEN_MEMO=0 encodes every prompt in full).
    mutable TokenMemo token_memo;
    std::vector<std::uint32_t> encode_prompt(std::string_view text) const {
        return TokenMemo::enabled_by_default() ? token_memo.encode(*tokenizer, text, true) : tokenizer->encode(text, true);
    }
    GenerationQueue& queue;
    std::shared_ptr<LoopMetrics> loop_metrics = std::make_shared<LoopMetrics>();
    std::uint64_t context_tokens;
    bool engine_samples;
    std::mutex mutex;
    std::deque<RecentRequest> recent;
    std::string state = "idle";
    std::condition_variable failed_health;
    bool failed_health_served = false;
    std::uint64_t requests_total = 0, requests_failed = 0;
    std::uint64_t spec_cycles_total = 0, spec_proposed_total = 0, spec_accepted_total = 0;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    // The shared power sampler runs from server start (a device bind has usually started it already).
    const bool power_started = (power::start_process_sampler(), true);
    const std::string instance = random_id("").substr(0, 16);  // this process's engine instance, chosen once (status, metrics)
    const std::int64_t start_unix = unix_now();
    std::int64_t armed_unix = 0;  // when this service armed the instrumentation's current period (0: armed elsewhere)
    // the expiry this service's arming requests carry (observe_expiry_seconds; 0: never; observe_arm)
    double expiry_seconds = 0.0;
    std::atomic<std::uint64_t> chat_sequence{0};
    Json capabilities_document;
    std::string capabilities_id;
    std::int64_t started_unix = unix_now();  // the Ollama tags "modified_at" of the resident model
    // Media kinds with a loaded adapter (ApiConfig::vision). Empty: no code below touches a request.
    std::vector<ApiMediaKind> media_kinds;
    mutable std::mutex media_mutex; // guards epoch publication and invalidation
    mutable std::vector<std::uint64_t> media_epochs; // per kind, the epoch whose cached state is live

    void build_media() {
        for (const auto& adapter : config.vision.adapters) {
            if (!adapter) throw std::invalid_argument("media adapter is null");
            ApiMediaKind entry;
            entry.kind = adapter->kind();
            if (entry.kind.empty() || adapter->identity().empty()) throw std::invalid_argument("media adapter needs a kind and an identity");
            for (const auto& other : media_kinds)
                if (other.kind == entry.kind) throw std::invalid_argument("two media adapters for kind " + entry.kind);
            if (!tokenizer) throw std::invalid_argument("media adapter requires a tokenizer");
            const auto ids = tokenizer->encode(adapter->placeholder(), true);
            if (ids.size() != 1U || session::is_embed_id(ids[0])) throw std::invalid_argument("media placeholder of kind " + entry.kind + " must tokenize to one id");
            for (const auto& other : media_kinds)
                if (other.placeholder == ids[0]) throw std::invalid_argument("media kinds share a placeholder id");
            entry.placeholder = ids[0];
            entry.adapter = adapter;
            media_epochs.push_back(adapter->epoch());
            media_kinds.push_back(std::move(entry));
        }
    }
    const ApiMediaKind* media_kind(std::string_view kind) const {
        for (const auto& entry : media_kinds) if (entry.kind == kind) return &entry;
        return nullptr;
    }
    // Front doors call this first. Without an adapter, or for a body without media, the caller's body comes back
    // (the same object: text requests take the path they always took).
    const Json& media_in(const Json& raw, media::Api api) const {
        if (media_kinds.empty() || !api_media) return raw;
        media::Normalized normalized;
        try { normalized = media::normalize(raw, api, config.vision.media); }
        catch (const media::MediaError& e) { throw ApiError(e.status, "invalid_request_error", e.what(), e.param); }
        if (normalized.items.empty()) return raw;
        auto& req = *api_media;
        req = ApiMediaState{};
        req.items = std::move(normalized.items);
        req.body = api == media::Api::chat_completions ? chat_media_text(normalized.body) : std::move(normalized.body);
        return req.body;
    }
    // The renderer text of a canonical media part {"type":<kind>,"media":k}; nullopt for every other part, which
    // keeps the handling it had. Parts are consumed in prompt order, so a part the normalizer did not write
    // (another role, a forged index) cannot pass.
    std::optional<std::string> media_text(const Json& part) const {
        auto* req = api_media;
        if (!req || req->items.empty() || !part.is_object()) return std::nullopt;
        const auto* index = part.find("media"); const auto* type = part.find("type");
        if (!index || !index->is_number() || !type || !type->is_string()) return std::nullopt;
        const auto* kind = media_kind(type->as_string());
        if (!kind) return std::nullopt;
        const auto next = req->kinds.size();
        if (next >= req->items.size() || index->as_double() != static_cast<double>(next))
            throw ApiError(400, "invalid_request_error", "media parts are written by the server and cannot be sent", "messages");
        std::size_t ordinal = 0;
        for (const auto* seen : req->kinds) if (seen == kind) ++ordinal;
        req->kinds.push_back(kind);
        return kind->adapter->part_text(ordinal);
    }
    // Chat Completions keeps its message list: each canonical part becomes a text part holding the placeholder.
    Json chat_media_text(const Json& body) const {
        const auto* messages = body.find("messages");
        if (!messages || !messages->is_array()) return body;
        Json converted = Json::array();
        for (const auto& message : messages->as_array()) {
            const auto* content = message.is_object() ? message.find("content") : nullptr;
            if (!content || !content->is_array()) { converted.push(message); continue; }
            Json parts = Json::array(); bool changed = false;
            for (const auto& part : content->as_array()) {
                if (auto text = media_text(part)) {
                    if (config.vision.chat_keep_media_part) {
                        parts.push(part);
                    } else {
                        Json t = Json::object(); t.set("type", Json("text")); t.set("text", Json(std::move(*text)));
                        parts.push(std::move(t));
                    }
                    changed = true;
                } else parts.push(part);
            }
            if (!changed) { converted.push(message); continue; }
            Json copy = Json::object();
            for (const auto& [key, value] : message.as_object()) copy.set(key, key == "content" ? parts : value);
            converted.push(std::move(copy));
        }
        Json out = Json::object();
        for (const auto& [key, value] : body.as_object()) out.set(key, key == "messages" ? converted : value);
        return out;
    }
    // Rendered tokens -> prompt ids: every placeholder becomes the ids of its item (one virtual id per row).
    void expand_media(ApiChatPrompt& prompt) const {
        auto& req = *api_media;
        const auto bad = [](const std::string& message) { throw ApiError(400, "invalid_request_error", message, "messages"); };
        const auto count = req.items.size();
        if (req.kinds.size() != count) bad("a media part is in a place this request does not accept");
        const auto first = req.kinds[0]->placeholder;
        std::size_t found = 0;
        for (auto& id : prompt.tokens) {
            if (session::is_embed_id(id)) bad("the prompt holds a reserved id");
            for (const auto& entry : media_kinds) {
                if (id != entry.placeholder) continue;
                if (found >= count || req.kinds[found] != &entry) bad("the prompt text holds a reserved media placeholder");
                ++found; id = first;
                break;
            }
        }
        if (found != count) bad("the rendered prompt does not hold one placeholder per media part");
        const auto text_tokens = prompt.tokens.size() - count;
        std::uint64_t room = context_tokens > text_tokens ? context_tokens - text_tokens : 0;
        std::uint64_t request_rows = config.vision.max_request_rows ? config.vision.max_request_rows : std::numeric_limits<std::uint64_t>::max();
        std::vector<std::vector<std::uint32_t>> layouts;
        std::vector<session::EmbedLease> leases;
        std::vector<ApiMediaSpan> spans;
        const auto no_room = [&](std::size_t i) {
            throw ApiError(400, "invalid_request_error", "media rows do not fit the context of " + std::to_string(context_tokens) + " tokens", req.items[i].param);
        };
        {
            for (std::size_t i = 0; i < count; ++i) {
                auto& adapter = *req.kinds[i]->adapter;
                const auto budget = static_cast<std::uint32_t>(std::min<std::uint64_t>({adapter.max_rows(), room, request_rows, session::kEmbedMaxRows}));
                if (!budget) no_room(i);
                ApiMediaSpan span;
                try { span = adapter.encode(req.items[i], budget); }
                catch (const media::MediaError& e) { throw ApiError(e.status, "invalid_request_error", e.what(), e.param.empty() ? req.items[i].param : e.param); }
                // an adapter refuses content it cannot represent with std::invalid_argument: the client's fault
                catch (const std::invalid_argument& e) { throw ApiError(400, "invalid_request_error", e.what(), req.items[i].param); }
                std::uint64_t rows = 0;
                bool valid = static_cast<bool>(span.lease) && !span.layout.empty();
                for (const auto id : span.layout) {
                    if (!valid) break;
                    if (!session::is_embed_id(id)) { valid = id != first; continue; }
                    valid = session::embed_handle(id) == span.lease.handle() && session::embed_row(id) < span.lease.rows().rows;
                    ++rows;
                }
                if (!valid) throw ApiError(500, "server_error", "media adapter returned an invalid span");
                if (rows > budget || span.layout.size() > room) no_room(i);
                // one handle space per service: the table is keyed by handle
                for (const auto& held : leases)
                    if (held.handle() == span.lease.handle() && held.rows().digest != span.lease.rows().digest)
                        throw ApiError(500, "server_error", "media adapters of one service must share one interner");
                room -= span.layout.size(); request_rows -= rows;
                layouts.push_back(span.layout); leases.push_back(span.lease); spans.push_back(std::move(span));
            }
            std::lock_guard lock(media_mutex);
            // A wrapped handle space reuses ids: cached state of the earlier epoch goes before this request runs.
            for (std::size_t k = 0; k < media_kinds.size(); ++k) {
                const auto epoch = media_kinds[k].adapter->epoch();
                if (epoch == media_epochs[k]) continue;
                if (!config.vision.on_epoch)
                    throw ApiError(503, "server_error", "media handle space wrapped and no owner withdraws the cached prefixes; restart the service");
                config.vision.on_epoch(epoch);
                media_epochs[k] = epoch;
            }
        }
        session::ExpandedPrompt expanded;
        try { expanded = session::expand_embed_rows(prompt.tokens, first, layouts); }
        catch (const std::invalid_argument& e) { throw ApiError(500, "server_error", std::string("media expansion failed: ") + e.what()); }
        prompt.stable_prefix = static_cast<std::uint32_t>(expanded.map_offset(prompt.stable_prefix));
        prompt.message_starts.clear(); // text-only proof ends when virtual rows are spliced in
        prompt.session_anchor = 0;
        prompt.tokens = std::move(expanded.tokens);
        prompt.embeds = std::make_shared<const session::EmbedTable>(std::move(leases));
        req.table = prompt.embeds;
        req.real = session::real_token_ids(prompt.tokens, prompt.embeds.get());
        req.receipts = Json::object(); req.listing = Json::array();
        std::vector<Json> listed(count);
        for (const auto& entry : media_kinds) {
            Json items = Json::array(); std::uint64_t kind_rows = 0;
            for (std::size_t i = 0; i < count; ++i) {
                if (req.kinds[i] != &entry) continue;
                const auto& run = expanded.runs[i]; const auto& span = spans[i]; const auto& item = req.items[i];
                static const char* const digits = "0123456789abcdef";
                std::string digest;
                for (std::size_t b = 0; b < 8; ++b) { digest += digits[item.digest[b] >> 4]; digest += digits[item.digest[b] & 15]; }
                Json grid = Json::array(); grid.push(Json(static_cast<std::uint64_t>(span.grid_h))); grid.push(Json(static_cast<std::uint64_t>(span.grid_w)));
                Json r = Json::object();
                r.set("index", Json(static_cast<std::uint64_t>(i))); r.set("rows", Json(static_cast<std::uint64_t>(run.rows)));
                r.set("tokens", Json(static_cast<std::uint64_t>(run.size))); r.set("grid", std::move(grid));
                r.set("preprocess_ms", Json(span.preprocess_ms)); r.set("encode_ms", Json(span.encode_ms));
                r.set("cache_hit", Json(span.cache_hit)); r.set("digest", Json(digest));
                items.push(std::move(r));
                Json l = Json::object();
                l.set("index", Json(static_cast<std::uint64_t>(i))); l.set("type", Json(entry.kind));
                l.set("offset", Json(static_cast<std::uint64_t>(run.offset))); l.set("tokens", Json(static_cast<std::uint64_t>(run.size)));
                l.set("rows", Json(static_cast<std::uint64_t>(run.rows)));
                listed[i] = std::move(l);
                kind_rows += run.rows;
            }
            if (items.size() == 0U) continue;
            Json receipt = Json::object();
            receipt.set("adapter", Json(entry.adapter->identity())); receipt.set("rows", Json(kind_rows));
            receipt.set(entry.kind + "s", std::move(items));
            req.receipts.set(entry.adapter->receipt_name(), std::move(receipt));
        }
        for (auto& entry : listed) req.listing.push(std::move(entry)); // /tokenize: prompt order whatever the kind
    }
    static bool skeleton_requested() {
        return api_request_scope && !api_request_scope->skeleton_requested.empty();
    }
    static Json with_extensions(Json receipt, const GenerationStats* stats) {
        const bool media = api_media && api_media->receipts.is_object();
        if (!receipt.is_object() || (!media && !skeleton_requested())) return receipt;
        Json out = Json::object(); // receipts can be shared objects: never edit in place
        for (const auto& [key, value] : receipt.as_object()) out.set(key, value);
        if (media) for (const auto& [key, value] : api_media->receipts.as_object()) out.set(key, value);
        if (skeleton_requested()) {
            const auto find_extra = [&](std::string_view key) -> std::string {
                if (!stats) return {};
                const auto it = std::find_if(stats->engine_extra.begin(), stats->engine_extra.end(),
                    [key](const auto& field) { return field.first == key; });
                return it == stats->engine_extra.end() ? std::string{} : it->second;
            };
            const bool parallel = !find_extra("skeleton_branches").empty();
            auto reason = api_request_scope->skeleton_decline;
            if (reason.empty()) {
                if (parallel) reason = "parallel";
                else if (stats) {
                    const auto fallback = find_extra("skeleton_fallback_reason");
                    reason = fallback.empty() ? "fallback" : fallback;
                } else reason = "pending";
            }
            Json decision = Json::object();
            decision.set("requested", Json(api_request_scope->skeleton_requested));
            decision.set("effective", Json(parallel ? "on" : "off"));
            decision.set("reason", Json(reason));
            const auto planner_ms = find_extra("skeleton_planner_ms");
            if (!planner_ms.empty()) decision.set("planner_ms", Json(std::stod(planner_ms)));
            const auto plan_class = find_extra("skeleton_plan_class");
            if (!plan_class.empty()) decision.set("plan_class", Json(plan_class));
            out.set("skeleton", std::move(decision));
        }
        return out;
    }

    static std::string last_user_text(const Json& body) {
        const auto* messages = body.find("messages");
        if (!messages || !messages->is_array()) {
            const auto* prompt = body.find("prompt");
            return prompt && prompt->is_string() ? prompt->as_string() : std::string{};
        }
        const auto& turns = messages->as_array();
        for (auto it = turns.rbegin(); it != turns.rend(); ++it) {
            const auto* role = it->find("role");
            if (!role || !role->is_string() || role->as_string() != "user") continue;
            const auto* content = it->find("content");
            if (!content) return {};
            if (content->is_string()) return content->as_string();
            std::string text;
            if (content->is_array()) for (const auto& part : content->as_array()) {
                const auto* value = part.find("text");
                if (value && value->is_string()) text += value->as_string();
            }
            return text;
        }
        return {};
    }

    bool sampled_constraints() const { return engine_samples && config.engine_constraints && config.engine_sampled_constraints; }
    bool sampled_logprobs() const { return engine_samples && config.engine_logprobs && config.engine_sampled_logprobs; }
    bool sampled_transforms() const { return engine_samples && config.engine_logit_transforms && config.engine_sampled_transforms; }
    bool sampled_thinking_budget() const { return engine_samples && config.engine_thinking_budget && config.engine_sampled_thinking_budget; }

    void build_capabilities() {
        Json out = Json::object();
        // Admission also checks the tokenizer. Do not promise a budget whose closing control
        // is missing or would end the request before the reserved answer.
        const bool budgets = config.engine_thinking_budget &&
                             thinking_closure_usable(*tokenizer, config.stop_tokens, config.reasoning_end_marker) &&
                             tokenizer->find(config.reasoning_end_marker) != tokenizer->eos_token();
        out.set("object", Json("strix.capabilities")); out.set("version", Json(1));
        out.set("model", Json(config.model_id)); out.set("context_tokens", Json(context_tokens));
        if (config.minimum_prompt_tokens) out.set("minimum_prompt_tokens", Json(std::uint64_t(config.minimum_prompt_tokens)));
        Json endpoints = Json::object();
        for (const char* name : {"chat", "completions", "messages"}) endpoints.set(name, Json(true));
        endpoints.set("responses", Json(config.responses)); out.set("endpoints", std::move(endpoints));
        Json sampling = Json::object();
        sampling.set("policy", Json(config.sampling_policy));
        sampling.set("greedy", Json(true)); sampling.set("sample", Json(engine_samples));
        sampling.set("sampled_constraints", Json(sampled_constraints()));
        sampling.set("sampled_logprobs", Json(sampled_logprobs()));
        sampling.set("sampled_transforms", Json(sampled_transforms()));
        sampling.set("sampled_thinking_budget", Json(budgets && sampled_thinking_budget()));
        sampling.set("positive_temperature", Json(engine_samples ? "sample" : config.sampling_policy == "reject" ? "reject" : "downgrade"));
        Json filters = Json::object();
        const auto filter = [&](const char* field, Json range, bool supported) {
            range.set("supported", Json(engine_samples && supported));
            filters.set(field, std::move(range));
        };
        const auto& support = config.engine_sampling_filters;
        filter("temperature", Json(Json::Object{{"min",0},{"max",config.maximum_temperature}}), support.temperature);
        filter("top_p", parse_json("{\"min\":0,\"min_exclusive\":true,\"max\":1}"), support.top_p);
        filter("min_p", parse_json("{\"min\":0,\"max\":1,\"max_exclusive\":true}"), support.min_p);
        filter("top_k", parse_json("{\"min\":0,\"max\":4294967295}"), support.top_k);
        filter("seed", Json(Json::Object{{"min", 0}, {"max", Json(config.maximum_seed)}}), support.seed);
        sampling.set("filters", std::move(filters));
        sampling.set("defaults", resolve_filters(Json::object()).filters);
        sampling.set("seed_echo", Json(engine_samples && config.stream_receipts));
        sampling.set("omitted_seed", Json(config.default_seed ? "server" : random_omitted_seed() ? "random" : "fixed"));
        sampling.set("filters_applied", Json(engine_samples ? "positive_temperature_only" : "unavailable"));
        out.set("sampling", std::move(sampling));
        Json stream = Json::object(); stream.set("sse", Json(true));
        stream.set("receipts", Json(config.stream_receipts)); stream.set("keepalive_seconds", Json(config.sse_keepalive_seconds));
        Json progress = Json::object();
        progress.set("interval_seconds", Json(config.sse_progress_seconds));
        progress.set("engine_reports", Json(config.engine_progress));
        stream.set("progress", std::move(progress));
        out.set("stream", std::move(stream));
        for (const char* name : {"json_schema", "json_object", "strict_tools", "penalties", "logit_bias", "logprobs", "retry",
                "prefill_progress", "response_storage", "required_tool_choice", "named_tool_choice",
                "grammar", "background", "conversation", "encrypted_reasoning", "image_input", "file_input"}) out.set(name, Json(false));
        out.set("prefill_progress", Json(config.engine_progress));
        out.set("loop_guard", Json::Object{{"policy", "repetition-guard-v1"}, {"default", "off"},
                                           {"modes", Json::Array{"off", "observe"}}, {"changes_tokens", false}});
        const bool guard = config.thinking_loop_guard &&
            thinking_closure_usable(*tokenizer, config.stop_tokens, config.reasoning_end_marker) &&
            tokenizer->find(config.reasoning_end_marker) != tokenizer->eos_token();
        Json guard_policy = Json::Object{{"policy", guard && thinking_guard_policy().span_dry ? "think-loop-guard-v3" : "think-loop-guard-v2"}, {"changes_tokens", true},
                                   {"default", guard}, {"greedy", guard}, {"sampled", guard && engine_samples},
                                   {"off", "strix.think_loop_guard"}};
        if (config.numeric_reasoning_effort || guard) {
            Json levels = Json::object();
            for (const auto& item : reasoning_efforts)
                levels.set(std::string(item.word), Json(static_cast<int>(item.level)));
            out.set("reasoning_effort", std::move(levels));
        }
        if (guard) guard_policy.set("recheck_threshold", Json(3));
        out.set("thinking_loop_guard", std::move(guard_policy));
        out.set("thinking_budget", Json(budgets));
        out.set("thinking_budget_policy", budgets ? Json("thinking-budget-v1") : Json());
        out.set("prompt_logprobs", Json(config.engine_prompt_logprobs));
        out.set("logprobs", Json(config.engine_logprobs)); out.set("penalties", Json(config.engine_logit_transforms)); out.set("logit_bias", Json(config.engine_logit_transforms));
        Json scoring = Json::object(); scoring.set("max_top_logprobs", Json(20)); scoring.set("basis", Json("target-row-log-softmax")); scoring.set("execution", Json(config.scoring_execution));
        if (sampled_logprobs()) scoring.set("sampled_basis", Json("sampling-distribution"));
        scoring.set("precision", Json(config.scoring_precision)); scoring.set("values", Json(config.engine_logit_transforms ? "raw, or transformed when logit transforms are active" : "raw"));
        scoring.set("prompt_logprobs", Json(config.engine_prompt_logprobs));
        if (config.engine_logprobs) out.set("scoring", std::move(scoring));
        if (config.engine_logit_transforms) {
            Json t = Json::object();
            t.set("identity", Json("logit-transform-v1"));
            const auto& routes = config.constraint_execution_routes;
            t.set("execution", routes.empty() ? Json("serial-host") : Json(routes.front()));
            t.set("sampling", Json(sampled_transforms()));
            out.set("logit_transforms", std::move(t));
        }
        out.set("json_object", Json(config.engine_constraints));
        out.set("json_schema", Json(config.engine_constraints));
        Json constraints = Json::object(), identities = Json::array(), routes = Json::array(), limits = Json::object();
        if (config.engine_constraints) {
            identities.push(Json("json-object")); identities.push(Json("strix-json-schema-v1"));
            for (const auto& route : config.constraint_execution_routes) routes.push(Json(route));
        }
        const ConstraintLimits bound;
        limits.set("schema_bytes", Json(static_cast<std::uint64_t>(bound.schema_bytes)));
        limits.set("nodes", Json(static_cast<std::uint64_t>(bound.nodes)));
        limits.set("depth", Json(static_cast<std::uint64_t>(bound.depth)));
        limits.set("properties", Json(static_cast<std::uint64_t>(bound.properties)));
        limits.set("enum_values", Json(static_cast<std::uint64_t>(bound.enum_values)));
        limits.set("max_string_length", Json(static_cast<std::uint64_t>(bound.max_string_length)));
        limits.set("max_output_bytes", Json(static_cast<std::uint64_t>(bound.max_output_bytes)));
        limits.set("compilation_steps", Json(static_cast<std::uint64_t>(bound.compilation_steps)));
        limits.set("literal_bytes", Json(static_cast<std::uint64_t>(bound.literal_bytes)));
        limits.set("trie_nodes", Json(static_cast<std::uint64_t>(bound.trie_nodes)));
        limits.set("alternative_expansions", Json(static_cast<std::uint64_t>(bound.alternative_expansions)));
        limits.set("mask_cache_bytes", Json(static_cast<std::uint64_t>(bound.mask_cache_bytes)));
        Json selection_routes=Json::array();
        if(config.engine_constraints || config.engine_thinking_budget || config.engine_logprobs || config.engine_logit_transforms)
            for(const auto& route:config.constraint_execution_routes)selection_routes.push(Json(route));
        out.set("selection_execution",std::move(selection_routes));
        constraints.set("identities", std::move(identities)); constraints.set("limits", std::move(limits));
        constraints.set("selection", Json("greedy")); constraints.set("sampling", Json(false));
        constraints.set("execution", std::move(routes)); out.set("constraints", std::move(constraints));
        out.set("default_max_tokens", Json(static_cast<std::uint64_t>(config.default_max_tokens)));
        out.set("default_thinking", Json(config.default_thinking));
        out.set("function_tools", Json(true)); out.set("plaintext_reasoning", Json(true));
        if (tool_deltas_requested) {
            Json policy = Json::object();
            policy.set("identity", Json(std::string(ToolCallStream::identity)));
            policy.set("requested", Json(true));
            policy.set("eligible", Json(tool_deltas_eligible));
            out.set("chat_tool_deltas", std::move(policy));
        }
        out.set("developer_role", Json("leading_system_message"));
        for (const auto& entry : media_kinds) {
            const auto& options = config.vision.media;
            out.set(entry.adapter->input_capability(), Json(true));
            Json m = Json::object();
            m.set("adapter", Json(entry.adapter->identity()));
            m.set("max_items", Json(static_cast<std::uint64_t>(options.limits.max_images)));
            m.set("max_item_bytes", Json(static_cast<std::uint64_t>(options.limits.max_image_bytes)));
            m.set("max_pixels", Json(static_cast<std::uint64_t>(options.limits.max_pixels)));
            m.set("max_rows_per_item", Json(static_cast<std::uint64_t>(entry.adapter->max_rows())));
            m.set("max_request_rows", Json(static_cast<std::uint64_t>(config.vision.max_request_rows)));
            m.set("remote_fetch", Json(options.fetch.mode == media::FetchMode::allowlist && options.fetcher ? "allowlist" : "off"));
            out.set(entry.adapter->receipt_name(), std::move(m));
        }
        // The instance's load-time declines (strix/profile/decline.hpp): absent when nothing was declined.
        set_declined_levers(out, profile::process_declines().snapshot());
        if (config.capabilities_extra) {
            config.capabilities_extra(out);
            Json canonical = Json::object();
            for (const auto& [key, value] : out.as_object()) if (key != "capabilities_id") canonical.set(key, value);
            out = std::move(canonical);
        }
        std::uint64_t hash = 14695981039346656037ULL;
        for (const char c_char : out.dump()) { const unsigned char c = static_cast<unsigned char>(c_char); hash ^= c; hash *= 1099511628211ULL; }
        char hex[17]; std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(hash));
        capabilities_id = hex;
        out.set("capabilities_id", Json(capabilities_id));
        capabilities_document = std::move(out);
    }

    double keepalive_seconds(const Json& body) const {
        if (const auto* s = body.find("strix"); s && s->is_object())
            if (!bool_or(*s, "keepalive", true)) return 0.0;
        return config.sse_keepalive_seconds;
    }
    double progress_seconds(const Json& body) const {
        if (const auto* s = body.find("strix"); s && s->is_object())
            if (!bool_or(*s, "progress", true)) return 0.0;
        return config.sse_progress_seconds;
    }
    struct StreamWriter {
        HttpResponseWriter& response;
        double interval;
        double progress_interval;
        GenerationProgress previous;
        std::chrono::steady_clock::time_point last_progress = std::chrono::steady_clock::now();
        StreamWriter(HttpResponseWriter& r, double keepalive, double progress)
            : response(r), interval(keepalive), progress_interval(progress) {}
        std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
        bool write(const std::string& bytes) {
            const bool ok = response.write(bytes);
            if (ok) last = std::chrono::steady_clock::now();
            return ok;
        }
        bool idle(const GenerationTicket& ticket) {
            const auto now = std::chrono::steady_clock::now();
            if (progress_interval > 0.0) {
                const auto progress = ticket.progress();
                if (progress.phase != GenerationPhase::queued && progress != previous &&
                    std::chrono::duration<double>(now - last_progress).count() >= progress_interval) {
                    Json value = Json::object();
                    value.set("phase", Json(progress.phase == GenerationPhase::decode ? "decode" : "prefill"));
                    value.set("prefilled_tokens", Json(progress.prefilled_tokens));
                    value.set("cached_tokens", Json(progress.cached_tokens));
                    value.set("total_tokens", Json(progress.total_tokens));
                    if (!write(": progress " + value.dump() + "\n\n")) return false;
                    previous = progress; last_progress = last;
                }
            }
            if (interval > 0.0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count() >= interval)
                return write(": keepalive\n\n");
            return !response.client_gone();
        }
    };

    static double expiry_from(const std::optional<double>& configured) {
        constexpr double longest = 1e9;  // seconds (a deadline stays representable)
        if (configured) return *configured > 0.0 ? std::min(*configured, longest) : 0.0;
        if (const char* env = ::strix::levers::raw("STRIX_SERVE_OBSERVE_EXPIRY_S"); env && *env) {
            char* end = nullptr;
            const double v = std::strtod(env, &end);
            if (end != env && *end == '\0' && v >= 0.0) return std::min(v, longest);
            std::fprintf(stderr, "STRIX_SERVE_OBSERVE_EXPIRY_S=%s is not a number of seconds >= 0: 60 s\n", env);
        }
        return 60.0;
    }
    Impl(ApiConfig c, std::shared_ptr<const ApiTokenizer> t, GenerationQueue& q, std::uint64_t context, bool samples)
        : config(std::move(c)), tokenizer(std::move(t)), queue(q), context_tokens(context),
          engine_samples(samples && config.engine_sampling_filters.temperature && config.engine_sampling_filters.seed),
          expiry_seconds(expiry_from(config.observe_expiry_seconds)) {
        if (config.reasoning_end_marker.empty()) throw std::invalid_argument("empty reasoning end marker");
        if (!config.allow_remote_planner) {
            config.allow_remote_planner = envcfg::strict_flag("STRIX_ALLOW_REMOTE_PLANNER", false);
        }
        if (config.planner_url.empty()) {
            if (const char* env_planner = envcfg::text("STRIX_PLANNER_URL"); env_planner && *env_planner) {
                config.planner_url = env_planner;
            }
        }
        if (!config.planner_url.empty()) {
            if (const auto err = validate_api_planner_url(
                    config.planner_url, /*allow_remote=*/true, config.planner_url);
                !err.empty()) {
                throw std::invalid_argument("invalid planner_url (STRIX_PLANNER_URL): " + err);
            }
        }
        if (config.skeleton_max_sections == 0U) {
            config.skeleton_max_sections = envcfg::number<std::uint32_t>(
                "STRIX_SOT_MAX_SECTIONS", 0U, 0U, SkeletonOrchestrator::kMaxAutoSections);
            if (config.skeleton_max_sections == 1U) {
                throw std::invalid_argument("STRIX_SOT_MAX_SECTIONS must be 0 (auto) or in [2, " +
                                            std::to_string(SkeletonOrchestrator::kMaxAutoSections) + "]");
            }
        } else if (config.skeleton_max_sections < 2U ||
                   config.skeleton_max_sections > SkeletonOrchestrator::kMaxAutoSections) {
            throw std::invalid_argument("skeleton_max_sections must be 0 (auto) or in [2, " +
                                        std::to_string(SkeletonOrchestrator::kMaxAutoSections) + "]");
        }
        if (config.skeleton_max_shell_bytes == 0U) {
            config.skeleton_max_shell_bytes = envcfg::number<std::size_t>(
                "STRIX_SOT_MAX_SHELL_BYTES", 0U, 0U, kMaxShellBytesCap);
            if (config.skeleton_max_shell_bytes > 0U && config.skeleton_max_shell_bytes < kMinMaxShellBytes) {
                throw std::invalid_argument("STRIX_SOT_MAX_SHELL_BYTES must be 0 (auto) or in [" +
                                            std::to_string(kMinMaxShellBytes) + ", " +
                                            std::to_string(kMaxShellBytesCap) + "]");
            }
        } else if (config.skeleton_max_shell_bytes < kMinMaxShellBytes ||
                   config.skeleton_max_shell_bytes > kMaxShellBytesCap) {
            throw std::invalid_argument("skeleton_max_shell_bytes must be 0 (auto) or in [" +
                                        std::to_string(kMinMaxShellBytes) + ", " +
                                        std::to_string(kMaxShellBytesCap) + "]");
        }
        if (!config.prefix_intermediate_limit) config.prefix_intermediate_limit = prefix_intermediate_limit();
        if (config.prefix_mark_block && config.prefix_intermediate_limit.value_or(0)) (void)prefix_replay_tail();
        build_media();
        if (config.capabilities) build_capabilities();
    }

    bool is_stop_token(std::uint32_t id) const {
        return std::find(config.stop_tokens.begin(), config.stop_tokens.end(), id) != config.stop_tokens.end();
    }
    void record(RecentRequest entry) {
        if (config.request_finished) return;
        if (!current_request_id.empty()) {
            if (!entry.id.empty() && entry.id != current_request_id) entry.response_id = entry.id;
            entry.id = current_request_id;
        }
        const std::lock_guard lock(mutex);
        ++requests_total;
        if (entry.status == "error") ++requests_failed;
        spec_cycles_total += entry.cycles;
        spec_proposed_total += entry.proposed;
        spec_accepted_total += entry.accepted;
        recent.push_front(std::move(entry));
        while (recent.size() > config.recent_requests) recent.pop_back();
    }

    static void refuse_unexecuted(const Json& body, bool allow_constraints = false, bool allow_selection = true) {
        try { serve::refuse_unexecuted(body, allow_constraints, allow_selection); }
        catch (const RequestFieldError& e) { throw ApiError(400, "invalid_request_error", e.what(), e.param); }
    }

    struct ResolvedSampling : SamplingParameters {
        Json filters = Json::object();
        bool requested_sample = false;
        const char* seed_source = "request"; // request | server (default_seed) | random | fixed (omitted)
    };
    static std::uint64_t unsigned_integer(const Json& value, const char* field, std::uint64_t maximum) {
        try { return serve::unsigned_integer(value, field, maximum); }
        catch (const RequestFieldError& e) { throw ApiError(400, "invalid_request_error", e.what(), e.param); }
    }
    // The omitted seed of a sampled request: fresh per request unless the service or the process pins it.
    bool random_omitted_seed() const {
        static const bool process_random = envcfg::flag("STRIX_SERVE_RANDOM_SEED", true, EnvFlagMatch::exact);
        return config.random_omitted_seed && process_random && !config.default_seed;
    }
    ResolvedSampling resolve_filters(const Json& body) const {
        ResolvedSampling s;
        const auto resolve = [&](const char* key, const auto& server, auto builtin, const auto& convert) {
            const auto* request = body.find(key);
            const bool supplied = request && !request->is_null();
            Json entry = Json::object();
            const auto value = supplied ? *request : server ? Json(static_cast<decltype(builtin)>(*server)) : Json(builtin);
            const auto operand = convert(value);
            entry.set("value", config.float_sampling_parameters ? Json(operand) : value);
            entry.set("source", Json(supplied ? "request" : server ? "server" : "builtin"));
            s.filters.set(key, entry);
            return operand;
        };
        const auto real = [&](const char* field, const auto& server, double builtin, double high,
                              bool open_low = false, bool open_high = false) {
            return resolve(field, server, builtin, [&](const Json& value) {
                try {
                    const auto number = finite_number(value, field, 0, high, open_low, open_high);
                    if (!config.float_sampling_parameters) return number;
                    if (!sampling_parameter_valid(number, 0, high, open_low, open_high))
                        throw RequestFieldError(field, std::string(field) + " is outside the sampler's float range");
                    return static_cast<double>(static_cast<float>(number));
                } catch (const RequestFieldError& e) { throw ApiError(400, "invalid_request_error", e.what(), e.param); }
            });
        };
        s.top_k = static_cast<std::uint32_t>(resolve("top_k", config.default_top_k, std::uint64_t{0},
            [](const Json& value) { return unsigned_integer(value, "top_k", UINT32_MAX); }));
        s.top_p = real("top_p", config.default_top_p, 1.0, 1, true);
        s.min_p = real("min_p", config.default_min_p, 0.0, 1, false, true);
        const double builtin_temperature = config.infer_filter_temperature
            ? omitted_token_sampling_temperature(s.top_k, static_cast<float>(s.top_p), static_cast<float>(s.min_p))
            : 0.0;
        s.temperature = real("temperature", config.default_temperature, builtin_temperature, config.maximum_temperature);
        s.requested_sample = s.temperature > 0.0;
        return s;
    }
    ResolvedSampling sampling(const Json& body, std::string& note, bool allow_constraints = false) const {
        refuse_unexecuted(body, allow_constraints);
        (void)parse_steering_request(body, config.steering_loaded);
        auto s = resolve_filters(body);
        if (config.default_seed) { s.seed = *config.default_seed; s.seeded = true; s.seed_source = "server"; }
        if (const auto* seed = body.find("seed"); seed && !seed->is_null()) {
            s.seed = unsigned_integer(*seed, "seed", config.maximum_seed); s.seeded = true; s.seed_source = "request";
        }
        if (s.requested_sample && !engine_samples) {
            note = "temperature ignored: this engine decodes greedy (exact)";
            static_cast<SamplingParameters&>(s) = SamplingParameters{};
        } else if (s.temperature == 0.0 && (s.top_k != 0 || s.top_p != 1.0 || s.min_p != 0.0)) {
            note = "filters ignored at temperature 0 (greedy)";
        }
        if (s.requested_sample && engine_samples) {  // the engine samples with float parameters: check those
            const auto& support = config.engine_sampling_filters;
            const auto require_filter = [](const char* field, bool supported) {
                if (!supported) throw ApiError(400, "invalid_request_error", std::string(field) + " is not supported by this sampling engine", field);
            };
            require_filter("top_k", s.top_k == 0 || support.top_k);
            require_filter("top_p", s.top_p == 1.0 || support.top_p);
            require_filter("min_p", s.min_p == 0.0 || support.min_p);
            if (!(static_cast<float>(s.temperature) > 0.0F))
                throw ApiError(400, "invalid_request_error", "temperature is too small to sample with", "temperature");
            if (!(static_cast<float>(s.top_p) > 0.0F)) throw ApiError(400, "invalid_request_error", "top_p is too small to sample with", "top_p");
            if (!(static_cast<float>(s.min_p) < 1.0F)) throw ApiError(400, "invalid_request_error", "min_p is too close to 1 to sample with", "min_p");
        }
        if (s.temperature > 0.0 && !s.seeded) {
            // No seed in the request and none configured: a fresh one per request, so a repeated ("regenerate")
            // request draws other uniforms. It is echoed (strix.seed, seed_source "random") and replays the request
            // exactly when sent back. random_omitted_seed = false / STRIX_SERVE_RANDOM_SEED=0 keeps the command
            // line's omitted seed instead. An explicit seed and temperature 0 never reach this branch.
            const bool random = random_omitted_seed();
            s.seed = random ? fresh_request_seed() : TokenSamplingPolicy{}.seed;
            s.seed_source = random ? "random" : "fixed";
            s.seeded = true;
        }
        return s;
    }
    std::uint32_t max_tokens(const Json& body, std::size_t prompt) const {
        const auto context = request_context_ceiling ? std::min(context_tokens, request_context_ceiling) : context_tokens;
        if (request_context_ceiling && prompt >= context)
            throw ApiError(400, "invalid_request_error", "prompt of " + std::to_string(prompt) + " tokens does not fit options.num_ctx of " +
                std::to_string(context) + " tokens (no truncation)", "num_ctx");
        if (config.exact_max_tokens) {
            const auto bound = [&](std::uint64_t count) {  // num_ctx bounds prompt + output; the served context only output
                if (request_context_ceiling) count = std::min<std::uint64_t>(count, context - prompt);
                return static_cast<std::uint32_t>(std::min(count, context ? std::min(context, std::uint64_t{UINT32_MAX}) : std::uint64_t{UINT32_MAX}));
            };
            for (const char* key : {"max_completion_tokens", "max_tokens"}) {
                if (const auto* value = body.find(key); value && !value->is_null()) {
                    const auto count = unsigned_integer(*value, key, UINT64_MAX);
                    if (!count) throw ApiError(400, "invalid_request_error", std::string(key)+" must be a positive integer", key);
                    return bound(count);
                }
            }
            return request_context_ceiling ? bound(config.default_max_tokens) : config.default_max_tokens;
        }
        double requested = config.default_max_tokens;
        for (const char* key : {"max_completion_tokens", "max_tokens"})
            if (const auto* v = body.find(key); v && !v->is_null()) {
                // Whole numbers only (a fraction was silently truncated); larger counts are clamped below.
                if (!v->is_number() || v->as_double() < 1.0 || std::floor(v->as_double()) != v->as_double()) throw ApiError(400, "invalid_request_error", std::string(key) + " must be a positive integer", key);
                requested = v->as_double();
                break;
            }
        if (prompt >= context)
            throw ApiError(400, "invalid_request_error", "prompt of " + std::to_string(prompt) + " tokens does not fit the context of " +
                std::to_string(context) + " tokens", "messages");
        const auto room = static_cast<double>(context - prompt);
        if (request_context_ceiling) requested = std::min(requested, room);
        if (config.strict_context_limit && requested > room)
            throw ApiError(400, "invalid_request_error", "request exceeds context capacity", "max_tokens");
        return static_cast<std::uint32_t>(std::max(1.0, std::min(requested, room)));
    }
    void authorize(const HttpRequest& request) const {
        if (config.api_key.empty()) return;
        const auto bearer = request.header("authorization");
        // Both comparisons always run, each in time independent of the key content.
        const bool by_bearer = secure_equal(bearer, "Bearer " + config.api_key);
        const bool by_header = secure_equal(request.header("x-api-key"), config.api_key);
        if (by_bearer || by_header) return;
        throw ApiError(401, "authentication_error", "invalid or missing API key");
    }

    // ---- Ollama-compatible contract (src/serve/ollama.cpp translates; the OpenAI handlers below execute) ----
    ollama::Served ollama_served() const {
        ollama::Served s;
        s.model_id = config.model_id;
        s.context_tokens = context_tokens;
        s.thinking = config.default_thinking;
        for (const auto& entry : media_kinds) if (entry.kind == "image") s.images = true;
        if (config.device_memory_provider) {
            if (const auto mem = config.device_memory_provider()) {
                const auto used = mem->device_used_bytes.value_or(
                    mem->weights_bytes + mem->kv_state_bytes + mem->workspace_bytes);
                s.size_bytes = mem->weights_bytes ? mem->weights_bytes : used;
                s.size_vram_bytes = used ? used : s.size_bytes;
            }
        }
        return s;
    }
    void ollama_api(const HttpRequest& request, HttpResponseWriter& response) {
        const auto served = ollama_served();
        const auto& path = request.path;
        const auto document = [&](const Json& out) { response.send(200, "application/json", out.dump()); };
        if (request.method == "GET" && path == "/api/version") { Json v = Json::object(); v.set("version", Json(config.ollama_api_version)); document(v); return; }
        if (request.method == "GET" && path == "/api/tags") { document(ollama::tags(served, started_unix)); return; }
        if (request.method == "GET" && path == "/api/ps") { document(ollama::ps(served)); return; }
        if (path == "/api/embed" || path == "/api/embeddings")
            throw ollama::RequestError(501, "embeddings_unsupported", "embeddings are not executed by this engine");
        for (const char* managed : {"/api/pull", "/api/push", "/api/create", "/api/copy", "/api/delete", "/api/blobs"})
            if (path == managed || path.starts_with(std::string(managed) + "/"))
                throw ollama::RequestError(501, "management_unsupported", "model management (" + path + ") is not supported: this server serves one resident model");
        const bool chat = path == "/api/chat", generate = path == "/api/generate", show = path == "/api/show";
        if (!chat && !generate && !show) throw ollama::RequestError(404, "unknown_route", "unknown route " + request.method + " " + path);
        if (request.method != "POST") throw ollama::RequestError(405, "method_not_allowed", path + " takes POST");
        Json body;
        try { body = parse_request_json(request.body); }
        catch (const JsonError& e) { throw ollama::RequestError(400, "invalid_json", std::string("invalid JSON body: ") + e.what()); }
        if (!body.is_object()) throw ollama::RequestError(400, "invalid_json", "the request body must be a JSON object");
        if (show) { ollama::require_model(body, served, true); document(ollama::show(served)); return; }
        try { refuse_moe_overrides(body); }
        catch (const RequestFieldError& e) { throw ollama::RequestError(400, "invalid_request_error", e.what()); }
        const auto route = chat ? ollama::Route::chat : ollama::Route::generate;
        auto translated = ollama::translate(route, body, served);
        ollama::ResponseWriter writer(response, route, config.model_id, translated.no_effect);
        if (translated.load_only) {  // the model is resident: a load probe runs nothing
            Json done = Json::object();
            done.set("model", Json(config.model_id)); done.set("created_at", Json(ollama::rfc3339_now()));
            if (chat) { Json m = Json::object(); m.set("role", Json("assistant")); m.set("content", Json("")); done.set("message", std::move(m)); }
            else done.set("response", Json(""));
            done.set("done", Json(true)); done.set("done_reason", Json("load"));
            if (!translated.stream) { document(done); return; }
            if (response.begin_stream(200, "application/x-ndjson")) { response.write(done.dump() + "\n"); response.end_stream(); }
            return;
        }
        if (!tokenizer) throw ApiError(503, "server_error", "tokenizer is unavailable");
        // The OpenAI route the request runs as: family validators and records see that route.
        HttpRequest as_openai;  // headers and peer only: the body is the translated Json below
        as_openai.method = request.method; as_openai.version = request.version;
        as_openai.headers = request.headers; as_openai.peer = request.peer;
        as_openai.path = as_openai.target = translated.raw ? "/v1/completions" : "/v1/chat/completions";
        if (config.validate_request) family_call([&] { config.validate_request(as_openai, translated.body); });
        struct Ceiling {
            explicit Ceiling(std::uint64_t n) : previous(request_context_ceiling) { request_context_ceiling = n; }
            ~Ceiling() { request_context_ceiling = previous; }
            std::uint64_t previous;
            Ceiling(const Ceiling&) = delete;
            Ceiling& operator=(const Ceiling&) = delete;
        } const ceiling(translated.context_ceiling);
        if (translated.raw) completions(as_openai, writer, translated.body);
        else chat_completions(writer, translated.body, false);  // the translator consumes complete calls
    }

    // ---- chat ----
    using ChatPrompt = ApiChatPrompt;
    // tool_choice "none": the history stays renderable, a closing instruction replaces the removed definitions when
    // the history holds tool activity, and a call the model still emits is withheld (parsed_output). Requests
    // without tool_choice "none" take render_chat_prompt unchanged.
    ChatPrompt chat_prompt(const Json& body) const {
        auto out = chat_prompt_text(body);
        if (api_media && !api_media->items.empty()) expand_media(out);
        return out;
    }
    ChatPrompt chat_prompt_text(const Json& body) const {
        if (!tool_choice_is_none(body)) return render_chat_prompt(body);
        const auto* messages = body.find("messages");
        auto hinted = messages ? messages_with_no_tools_hint(*messages, config.no_tools_hint ? std::string_view(*config.no_tools_hint) : std::string_view(no_tools_hint))
                               : std::optional<Json>{};
        ChatPrompt out;
        if (hinted) { Json copy = body; copy.set("messages", std::move(*hinted)); out = render_chat_prompt(copy); }
        else out = render_chat_prompt(body);
        out.tools_off = true;
        return out;
    }
    ChatPrompt render_chat_prompt(const Json& body) const {
        if (!tokenizer) throw ApiError(503, "server_error", "tokenizer is unavailable");
        if (config.prepare_chat) return family_call([&] { return config.prepare_chat(body); });
        const auto* messages = body.find("messages");
        if (!messages || !messages->is_array() || messages->size() == 0U)
            throw ApiError(400, "invalid_request_error", "messages must be a non-empty array", "messages");
        ChatTemplateInput input;
        Json normalized = Json::array();
        for (const auto& message : messages->as_array()) {
            if (!message.is_object()) throw ApiError(400, "invalid_request_error", "every message must be an object", "messages");
            Json copy = message;
            if (!copy.find("reasoning_content")) if (const auto* r = copy.find("reasoning"); r && r->is_string()) copy.set("reasoning_content", *r);
            normalized.push(std::move(copy));
        }
        input.messages = normalized;
        const bool tools_off = tool_choice_is_none(body);
        if (const auto* tools = body.find("tools"); tools && tools->is_array() && !tools_off) input.tools = *tools;
        const auto* kwargs = body.find("chat_template_kwargs");
        const auto kwarg = [&](std::string_view key) -> const Json* {
            if (kwargs && kwargs->is_object()) if (const auto* v = kwargs->find(key)) return v;
            return body.find(key);
        };
        if (const auto* v = kwarg("enable_thinking"); v && v->is_bool()) input.enable_thinking = v->as_bool();
        else if (!config.default_thinking) input.enable_thinking = false;
        if (const auto* v = kwarg("preserve_thinking"); v && v->is_bool()) input.preserve_thinking = v->as_bool();
        if (const auto* v = kwarg("reasoning_effort"); v && !v->is_null()) {
            const auto number = v->is_number() ? exact_integer(v->number_source()) : std::nullopt;
            if (!v->is_string() && (!number || *number < 1 || *number > 100))
                throw ApiError(400, "invalid_request_error", "expected an effort name or integer 1..100", "reasoning_effort");
            auto effort = v->is_string() ? v->as_string() : std::to_string(*number);
            if (!config.numeric_reasoning_effort && !config.thinking_loop_guard && effort == "minimal") effort = "low";
            if (effort == "none") input.enable_thinking = false;
            else {
                const auto& off = config.thinking_off_efforts;
                if (std::find(off.begin(), off.end(), effort) != off.end()) input.enable_thinking = false;
                else if (!kwarg("enable_thinking")) input.enable_thinking = true;
                input.reasoning_effort = effort;
            }
        }
        std::string text;
        std::vector<std::size_t> breaks;
        std::size_t generation_boundary = std::string::npos;
        input.literal_breaks = &breaks;
        input.generation_boundary = &generation_boundary;
        try { text = config.chat_renderer ? config.chat_renderer(input) : render_chat_template(input); }
        catch (const ChatTemplateError& error) { throw ApiError(400, "invalid_request_error", error.what(), "messages"); }
        ChatPrompt out;
        input.literal_breaks = nullptr;
        input.generation_boundary = nullptr;
        if (breaks.empty()) out.tokens = encode_prompt(text);
        else {
            breaks.push_back(text.size());
            std::size_t start = 0;
            for (const auto end : breaks) {
                const auto part = tokenizer->encode(std::string_view(text).substr(start, end - start), true);
                out.tokens.insert(out.tokens.end(), part.begin(), part.end());
                start = end;
            }
        }
        out.thinking = !input.enable_thinking || *input.enable_thinking;
        out.tools = input.tools;
        if (config.prefix_mark_block && config.prefix_intermediate_limit.value_or(0) &&
            (!api_media || api_media->items.empty())) {
            ChatTemplateInput head = input;
            head.add_generation_prompt = false;
            const MessageStartIdentity identity{config.model_id, config.prefix_mark_salt};
            auto& history = head.messages.as_array();
            const auto previous = [&]() -> std::optional<std::uint32_t> {
                history.pop_back();
                try {
                    const auto prefix = config.chat_renderer ? config.chat_renderer(head) : render_chat_template(head);
                    return message_start(text, out.tokens, prefix, identity, identity,
                        [&](std::string_view part) { return tokenizer->encode(part, true); });
                } catch (const ChatTemplateError&) { return {}; } // not all partial histories are renderable
            };
            out.message_starts = verified_message_starts(history.size(), *config.prefix_intermediate_limit,
                                                          config.prefix_mark_block, prefix_replay_tail() != 0U, previous);
        }
        // the session anchor: the same messages rendered without the generation header, when both sides of that
        // seam tokenize as they do in the prompt (a text prompt of a request that names a session)
        if (config.session_anchor && input.add_generation_prompt && (!api_media || api_media->items.empty()))
            if (const auto* session = body.find("session"); session && session->is_string()) {
                ChatTemplateInput head = input;
                head.add_generation_prompt = false;
                const MessageStartIdentity identity{"session-anchor", {}};
                try {
                    const auto history = config.chat_renderer ? config.chat_renderer(head) : render_chat_template(head);
                    auto cut = message_start(text, out.tokens, history, identity, identity,
                        [&](std::string_view part) { return tokenizer->encode(part, true); });
                    if (!cut && generation_boundary < text.size())
                        cut = message_start(text, out.tokens, std::string_view(text).substr(0, generation_boundary),
                            identity, identity, [&](std::string_view part) { return tokenizer->encode(part, true); });
                    if (cut) out.session_anchor = *cut;
                } catch (const ChatTemplateError&) {}
            }
        // the stable prefix: the leading system messages and the tools rendered alone, when their tokens begin the prompt
        std::size_t lead = 0;
        while (lead + 1U < normalized.size()) {
            const auto* role = normalized.as_array()[lead].find("role");
            if (!role || !role->is_string() || role->as_string() != "system") break;
            ++lead;
        }
        if (lead > 0U) {
            ChatTemplateInput head = input;
            Json system = Json::array();
            for (std::size_t i = 0; i < lead; ++i) system.push(normalized.as_array()[i]);
            head.messages = system;
            head.add_generation_prompt = false;
            try {
                const auto ids = encode_prompt(config.chat_renderer ? config.chat_renderer(head) : render_chat_template(head));
                if (ids.size() < out.tokens.size() && std::equal(ids.begin(), ids.end(), out.tokens.begin()))
                    out.stable_prefix = static_cast<std::uint32_t>(ids.size());
            } catch (const ChatTemplateError&) {}
        }
        return out;
    }

    std::shared_ptr<const ConstraintSpec> json_constraint(const Json& body, const ChatPrompt& prompt,
        const ResolvedSampling& sampling_params, const std::vector<std::string>& stops, bool responses = false) const {
        const Json* format = body.find("response_format");
        std::string prefix = "response_format";
        if (responses) {
            const auto* text = body.find("text");
            format = text && text->is_object() ? text->find("format") : nullptr;
            prefix = "text.format";
        }
        if (!format || format->is_null()) return {};
        const auto bad = [&](const std::string& path, const std::string& message) {
            throw ApiError(400, "invalid_request_error", message, path);
        };
        const auto* type = format->is_object() ? format->find("type") : nullptr;
        if (!type || !type->is_string()) bad(prefix, "format must be an object with a string type");
        const auto& kind = type->as_string();
        if (kind == "text") return {};
        if (kind != "json_object" && kind != "json_schema") bad(prefix, "unsupported response format");
        if (sampling_params.requested_sample && !sampled_constraints())
            bad(prefix, "positive temperature with constraints requires sampled_constraints (see /v1/capabilities)");
        if (!config.engine_constraints) bad(prefix, "this engine does not execute constraints (see /v1/capabilities)");
        auto spec = std::make_shared<ConstraintSpec>();
        spec->identity = kind == "json_object" ? "json-object" : "strix-json-schema-v1";
        const Json* envelope = format;
        if (kind == "json_schema" && !responses) { envelope = format->find("json_schema"); prefix += ".json_schema"; }
        if (!envelope || !envelope->is_object()) bad(prefix, "json_schema must be an object");
        if (const auto* strict = envelope->find("strict"); strict && !strict->is_bool()) bad(prefix + ".strict", "strict must be a boolean");
        try {
            if (kind == "json_object") spec->program = shared_constraint_program_cache().json_object();
            else {
                const auto* name = envelope->find("name");
                if (!name || !name->is_string() || name->as_string().empty()) bad(prefix + ".name", "name must be a nonempty string");
                const auto* schema = envelope->find("schema");
                if (!schema) bad(prefix + ".schema", "schema is required");
                spec->program = shared_constraint_program_cache().json_schema(*schema);
            }
        } catch (const SchemaError& e) {
            throw ApiError(400, "invalid_request_error", e.what(), prefix + ".schema" + (e.path.empty() ? "" : "." + e.path),
                std::string(e.what()).find("unsupported") != std::string::npos || std::string(e.what()).find("Unsupported") != std::string::npos
                    ? "unsupported_schema_keyword" : "invalid_schema", e.keyword);
        }
        if (std::any_of(stops.begin(), stops.end(), [](const auto& stop) { return !stop.empty(); })) bad("stop", "stop strings cannot be combined with constraints");
        const auto* choice = body.find("tool_choice");
        const bool tools_off = choice && choice->is_string() && choice->as_string() == "none";
        if (const auto* tools = body.find("tools"); tools && tools->is_array() && tools->size() && !tools_off) bad("tools", "tools cannot be combined with constraints");
        spec->eos_ids = config.stop_tokens;
        const auto eos = tokenizer->eos_token();
        if (eos < tokenizer->vocab_size() && std::find(spec->eos_ids.begin(), spec->eos_ids.end(), eos) == spec->eos_ids.end()) spec->eos_ids.push_back(eos);
        spec->starts_in_reasoning = prompt.thinking;
        const auto end = tokenizer->find(config.reasoning_end_marker);
        if (end < tokenizer->vocab_size() && std::find(spec->eos_ids.begin(), spec->eos_ids.end(), end) == spec->eos_ids.end()) spec->end_thinking_id = end;
        if (prompt.thinking && !spec->end_thinking_id) bad(responses ? "text.format" : "response_format", "constraints unavailable: missing end-thinking token");
        return spec;
    }
    std::shared_ptr<const ConstraintSpec> selection_policy(const Json& body,
        std::shared_ptr<const ConstraintSpec> base, const std::vector<std::uint32_t>& prompt,
        const ResolvedSampling& params, bool completion = false, const session::EmbedTable* embeds = nullptr) const {
        const auto bad = [](const std::string& field, const std::string& message) {
            throw ApiError(400, "invalid_request_error", message, field);
        };
        LogitTransform t;
        const auto number = [&](const char* key, double fallback, double lo, double hi) {
            const auto* v = body.find(key); if (!v || v->is_null()) return fallback;
            if (!v->is_number() || !std::isfinite(v->as_double()) || v->as_double() < lo || v->as_double() > hi)
                bad(key, std::string(key) + " is out of range");
            return v->as_double();
        };
        t.presence = number("presence_penalty", 0, -kMaxTokenPenalty, kMaxTokenPenalty);
        t.frequency = number("frequency_penalty", 0, -kMaxTokenPenalty, kMaxTokenPenalty);
        t.repetition = number("repetition_penalty", 1, kMinRepetitionPenalty, kMaxRepetitionPenalty);
        if (const auto* bias = body.find("logit_bias"); bias && !bias->is_null()) {
            if (!bias->is_object() || bias->size() > 1024) bad("logit_bias", "logit_bias must be an object with at most 1024 entries");
            for (const auto& [key, value] : bias->as_object()) {
                std::uint32_t id = 0; const auto parsed = std::from_chars(key.data(), key.data() + key.size(), id);
                if (key.empty() || parsed.ec != std::errc{} || parsed.ptr != key.data() + key.size() || key != std::to_string(id) || id >= tokenizer->vocab_size() ||
                    !value.is_number() || !std::isfinite(value.as_double()) || value.as_double() < -100 || value.as_double() > 100)
                    bad("logit_bias", "invalid vocabulary ID or bias (expected [-100,100])");
                t.bias.emplace_back(id, value.as_double());
            }
        }
        bool scores = false;
        std::uint32_t top = 0;
        if (const auto* v = body.find("logprobs"); v && !v->is_null()) {
            const bool neutral = config.timed_completion_envelope && !config.engine_logprobs && ((v->is_bool() && !v->as_bool()) ||
                (!params.requested_sample && v->is_number() && exact_integer(v->number_source()) == std::optional<std::uint64_t>{0}));
            if (neutral) { /* Legacy neutral scoring field: no target row scores. */ }
            else if (completion) {
                if (!v->is_number() || v->as_double() < 0 || v->as_double() > 5 || std::floor(v->as_double()) != v->as_double())
                    bad("logprobs", "completions logprobs must be an integer in [0,5]");
                scores = true; top = static_cast<std::uint32_t>(v->as_int());
            } else {
                if (!v->is_bool()) bad("logprobs", "logprobs must be boolean");
                scores = v->as_bool();
            }
        }
        if (const auto* include = body.find("include"); include && include->is_array())
            for (const auto& v : include->as_array()) if (v.is_string() && v.as_string() == "message.output_text.logprobs") scores = true;
        if (body.find("top_logprobs")) {
            const double n = number("top_logprobs", 0, 0, 20);
            if (std::floor(n) != n) bad("top_logprobs", "top_logprobs must be an integer in [0,20]");
            if (completion && n > 0) bad("top_logprobs", "completions uses logprobs in [0,5]");
            top = completion ? top : static_cast<std::uint32_t>(n); scores = scores || top > 0;
        }
        if (const auto* v = body.find("prompt_logprobs"); v && !v->is_null() && !config.engine_prompt_logprobs)
            bad("prompt_logprobs", "this engine does not score prompt tokens (see /v1/capabilities)");
        if (scores) {
            const auto* field = body.find("logprobs") || body.find("include") ? "logprobs" : "top_logprobs";
            if (params.requested_sample && !sampled_logprobs())
                bad(field, "positive temperature with logprobs requires sampled_logprobs (see /v1/capabilities)");
            if (!config.engine_logprobs) bad(field, "this engine does not execute logprobs (see /v1/capabilities)");
        }
        if (t.active()) {
            const auto* field = t.presence != 0 ? "presence_penalty" : t.frequency != 0 ? "frequency_penalty" : t.repetition != 1 ? "repetition_penalty" : "logit_bias";
            if (params.requested_sample && !sampled_transforms())
                bad(field, "positive temperature with logit transforms requires sampled_transforms (see /v1/capabilities)");
            if (!config.engine_logit_transforms) bad(field, "this engine does not execute logit transforms (see /v1/capabilities)");
        }
        if (!scores && !t.active()) return base;
        auto spec = base ? std::make_shared<ConstraintSpec>(*base) : std::make_shared<ConstraintSpec>();
        // The transform's prompt history is vocabulary ids at the prompt's positions: a media prompt holds virtual ids
        // (bit 31), which index no logit; each stands for the real token of its span there. Built only here: a
        // request without scores or a transform returned above and copies no prompt.
        spec->transform = std::move(t); spec->logprobs = scores; spec->top_logprobs = top;
        spec->prompt_ids = embeds ? session::real_token_ids(prompt, embeds) : prompt;
        if (!base) spec->eos_ids = config.stop_tokens;
        return spec;
    }
    Json score_json(const TokenScore& score) const {
        const auto token = [&](std::uint32_t id, const std::optional<double>& value) {
            Json out = Json::object(), bytes = Json::array(); const auto raw = tokenizer->token_bytes(id);
            for (const char b_char : raw) { const unsigned char b = static_cast<unsigned char>(b_char); bytes.push(Json(static_cast<std::uint64_t>(b))); }
            out.set("token", Json(sanitize_utf8(raw))); out.set("bytes", std::move(bytes));
            out.set("logprob", value ? Json(*value) : Json()); return out;
        };
        auto out = token(score.id, score.logprob); Json top = Json::array();
        for (const auto& [id, value] : score.top) top.push(token(id, value));
        out.set("top_logprobs", std::move(top));
        if (score.forced_control) out.set("forced_control", Json(true));
        return out;
    }
    static Json chat_scores(Json content) { Json out = Json::object(); out.set("content", std::move(content)); return out; }
    static Json completion_scores(const Json& content, std::uint64_t& offset) {
        Json out = Json::object(), tokens = Json::array(), values = Json::array(), tops = Json::array(), offsets = Json::array();
        for (const auto& score : content.as_array()) {
            const auto& text = *score.find("token"); tokens.push(text); values.push(*score.find("logprob"));
            offsets.push(Json(offset)); offset += text.as_string().size();
            Json top = Json::object(); for (const auto& v : score.find("top_logprobs")->as_array()) top.set(v.find("token")->as_string(), *v.find("logprob"));
            tops.push(std::move(top));
        }
        out.set("tokens", std::move(tokens)); out.set("token_logprobs", std::move(values)); out.set("top_logprobs", std::move(tops)); out.set("text_offset", std::move(offsets)); return out;
    }
    static unsigned request_effort(const Json& body) {
        const auto* kwargs = body.find("chat_template_kwargs");
        const auto* effort = kwargs ? kwargs->find("reasoning_effort") : nullptr;
        if (!effort) effort = body.find("reasoning_effort");
        if (const auto* output = body.find("output_config"); !effort && output) effort = output->find("effort");
        if (!effort || effort->is_null()) return 75;
        if (effort->is_number()) {
            const auto number = exact_integer(effort->number_source());
            if (number && *number >= 1 && *number <= 100) return static_cast<unsigned>(*number);
        }
        if (effort->is_string()) {
            if (const auto level = effort_level(effort->as_string())) return *level;
        }
        throw ApiError(400, "invalid_request_error", "invalid reasoning effort", "reasoning_effort");
    }

    std::shared_ptr<const ConstraintSpec> constraint(const Json& body, const ChatPrompt& prompt,
        const ResolvedSampling& params, const std::vector<std::string>& stops, std::uint32_t budget,
        bool responses = false) const {
        auto base = selection_policy(body, json_constraint(body, prompt, params, stops, responses), prompt.tokens, params,
            false, prompt.embeds.get());
        const auto* options = body.find("strix");
        const auto* policy = options && options->is_object() ? options->find("thinking_policy") : nullptr;
        const bool fields = options && options->is_object() &&
            (options->find("max_thinking_tokens") || options->find("answer_room_tokens"));
        if (config.thinking_loop_guard && prompt.thinking && !policy && fields &&
            !options->find("answer_room_tokens")) return base;
        const auto* top_budget = body.find("thinking_budget");
        const auto* top_max_thinking = body.find("max_thinking_tokens");
        const bool top_budget_set = (top_budget && !top_budget->is_null()) || (top_max_thinking && !top_max_thinking->is_null());
        if (!policy && !fields && !top_budget_set) {
            if (base && !base->program && !base->thinking) {
                auto selection = std::make_shared<ConstraintSpec>(*base);
                selection->starts_in_reasoning = prompt.thinking;
                const auto end = tokenizer->find(config.reasoning_end_marker);
                if (end != UINT32_MAX && end < tokenizer->vocab_size()) selection->end_thinking_id = end;
                return selection;
            }
            return base;
        }
        const auto bad = [](const std::string& field, const std::string& message) {
            throw ApiError(400, "invalid_request_error", message, field);
        };
        const bool from_top = !policy && !fields && top_budget_set;
        const char* top_field = (top_budget && !top_budget->is_null()) ? "thinking_budget" : "max_thinking_tokens";
        if (!from_top && (!policy || !policy->is_string() || policy->as_string() != "thinking-budget-v1"))
            bad("strix.thinking_policy", "unknown thinking policy; expected thinking-budget-v1");
        if (params.requested_sample && !sampled_thinking_budget())
            bad(from_top ? top_field : "strix.thinking_policy", "positive temperature with thinking budgets requires sampled_thinking_budget (see /v1/capabilities)");
        if (!config.engine_thinking_budget) bad(from_top ? top_field : "strix.thinking_policy", "this engine does not execute thinking budgets");
        if (!prompt.thinking) bad(from_top ? top_field : "strix.thinking_policy", "thinking is disabled for this request");
        const auto integer = [&](const Json* value, const std::string& field, std::uint32_t fallback, bool required) {
            if (!value && !required) return fallback;
            if (!value || !value->is_number() || value->as_double() < (required ? 1.0 : 0.0) ||
                value->as_double() > UINT32_MAX || value->as_double() != static_cast<double>(value->as_int()))
                bad(field, "thinking budget must be an integer in range");
            return static_cast<std::uint32_t>(value->as_int());
        };
        ThinkingPolicy thinking;
        if (from_top) {
            const Json* budget_val = (top_budget && !top_budget->is_null()) ? top_budget : top_max_thinking;
            thinking.max_thinking_tokens = integer(budget_val, top_field, 0, true);
        } else if (config.numeric_reasoning_effort && !options->find("max_thinking_tokens")) {
            thinking.max_thinking_tokens = effort_budget(budget, request_effort(body));
        } else {
            thinking.max_thinking_tokens = integer(options->find("max_thinking_tokens"), "strix.max_thinking_tokens", 0, true);
        }
        // An explicit answer room is kept as given; omitted, the answer gets what remains after the thinking budget and
        // its closure (resolved below, once the closure length is known).
        const auto* explicit_room = !from_top && options && options->is_object() ? options->find("answer_room_tokens") : nullptr;
        const bool room_given = explicit_room && !explicit_room->is_null();
        thinking.answer_room_tokens = room_given ? integer(explicit_room, "strix.answer_room_tokens", 0, false) : 0U;
        auto spec = base ? std::make_shared<ConstraintSpec>(*base) : std::make_shared<ConstraintSpec>();
        spec->starts_in_reasoning = true;
        spec->eos_ids = config.stop_tokens;
        const auto eos = tokenizer->eos_token();
        if (eos < tokenizer->vocab_size() && std::find(spec->eos_ids.begin(), spec->eos_ids.end(), eos) == spec->eos_ids.end()) spec->eos_ids.push_back(eos);
        if (!thinking_closure_usable(*tokenizer, spec->eos_ids, config.reasoning_end_marker))
            bad(from_top ? top_field : "strix.thinking_policy", "missing usable end-thinking control token");
        const auto end = tokenizer->find(config.reasoning_end_marker);
        spec->end_thinking_id = end;
        thinking.closure_ids = thinking_closure(*tokenizer, end, config.reasoning_closure_suffix);
        if (!room_given) {
            const auto used = static_cast<std::uint64_t>(thinking.max_thinking_tokens) + thinking.closure_ids.size();
            if (used >= budget) bad(from_top ? top_field : "strix.max_thinking_tokens", "the thinking budget and its closure leave no answer room within max_tokens");
            thinking.answer_room_tokens = static_cast<std::uint32_t>(budget - used);
        }
        if (static_cast<std::uint64_t>(thinking.answer_room_tokens) + thinking.closure_ids.size() > budget)
            bad(from_top ? top_field : "strix.answer_room_tokens", "answer room plus thinking closure exceeds effective max_tokens");
        thinking.reasoning_limit = std::min(thinking.max_thinking_tokens,
            budget - thinking.answer_room_tokens - static_cast<std::uint32_t>(thinking.closure_ids.size()));
        if (std::any_of(stops.begin(), stops.end(), [](const auto& stop) { return !stop.empty(); })) bad(from_top ? top_field : "strix.thinking_policy", "stop strings cannot be combined with thinking budgets");
        const auto* choice = body.find("tool_choice");
        const bool tools_off = choice && choice->is_string() && choice->as_string() == "none";
        if (const auto* tools = body.find("tools"); tools && tools->is_array() && tools->size() && !tools_off)
            bad(from_top ? top_field : "strix.thinking_policy", "tools cannot be combined with thinking budgets");
        spec->thinking = std::move(thinking);
        return spec;
    }
    void selection_json(Json& out, const ConstraintSpec& spec, const ConstraintVerdict& verdict, bool sampled = false) const {
        out.set("selection_execution",Json(verdict.execution));
        out.set("selection_fallback",verdict.execution_fallback.empty()?Json():Json(verdict.execution_fallback));
        if (spec.transform.active()) {
            Json t = Json::object(); t.set("presence", Json(spec.transform.presence)); t.set("frequency", Json(spec.transform.frequency));
            t.set("repetition", Json(spec.transform.repetition)); t.set("bias_entries", Json(static_cast<std::uint64_t>(spec.transform.bias.size())));
            out.set("transform", std::move(t)); out.set("unconstrained_greedy_equal", Json(false));
            if (!sampled) { out.set("sampling", Json("greedy-logit-transform-v1")); out.set("sampling_effective", Json("greedy-logit-transform-v1")); }
        }
        if (spec.logprobs) {
            Json scoring = Json::object(); scoring.set("basis", Json(sampled ? "sampling-distribution" : "target-row-log-softmax"));
            scoring.set("execution", Json(config.scoring_execution));
            scoring.set("precision", Json(config.scoring_precision));
            scoring.set("values", Json(spec.transform.active() ? "transformed" : "raw"));
            scoring.set("transform", Json(spec.transform.active() ? "logit-transform-v1" : "none")); scoring.set("constrained", Json(bool(spec.program)));
            out.set("scoring", std::move(scoring));
        }
        if (spec.program) out.set("constraint", constraint_json(spec, verdict));
        if (spec.thinking) {
            Json t = Json::object(), ids = Json::array();
            t.set("policy", Json("thinking-budget-v1"));
            t.set("max_thinking_tokens", Json(static_cast<std::uint64_t>(spec.thinking->max_thinking_tokens)));
            t.set("answer_room_tokens", Json(static_cast<std::uint64_t>(spec.thinking->answer_room_tokens)));
            t.set("closure", Json(verdict.closure)); t.set("reasoning_tokens", Json(static_cast<std::uint64_t>(verdict.reasoning_tokens)));
            for (const auto id : verdict.forced_ids) ids.push(Json(static_cast<std::uint64_t>(id)));
            t.set("forced_ids", std::move(ids));
            t.set("status", Json(verdict.status));
            if (!verdict.reason.empty()) t.set("reason", Json(verdict.reason));
            out.set("thinking", std::move(t));
        }
    }
    static Json constraint_json(const ConstraintSpec& spec, const ConstraintVerdict& verdict) {
        Json out = Json::object();
        out.set("identity", Json(spec.identity)); out.set("selection", Json("greedy-lowest-id"));
        out.set("execution", Json(verdict.execution)); out.set("phase", Json(verdict.phase));
        out.set("status", Json(verdict.status)); out.set("accepting", Json(verdict.accepting));
        out.set("reason", verdict.reason.empty() ? Json() : Json(verdict.reason));
        Json profile = Json::object();
        profile.set("rows", Json(verdict.profile_rows)); profile.set("mask_ms", Json(verdict.profile_mask_ms));
        profile.set("select_ms", Json(verdict.profile_select_ms)); profile.set("window_rows", Json(verdict.profile_window_rows));
        profile.set("window_row_ms", Json(verdict.profile_window_row_ms)); profile.set("known_rows", Json(verdict.profile_known_rows));
        profile.set("ranked_rows", Json(verdict.profile_ranked_rows));
        profile.set("ahead_rows", Json(verdict.profile_ahead_rows)); profile.set("ahead_masks", Json(verdict.profile_ahead_masks));
        profile.set("ahead_ms", Json(verdict.profile_ahead_ms));
        out.set("host_profile", std::move(profile)); return out;
    }
    ConstraintVerdict initial_verdict(const ConstraintSpec& spec) const {
        ConstraintVerdict v; v.phase = spec.starts_in_reasoning ? "reasoning" : "answer";
        if (!config.constraint_execution_routes.empty()) v.execution = config.constraint_execution_routes.front();
        return v;
    }

    // Drives one ticket: decodes tokens to text, applies stop strings, hands text to `on_text`.
    struct Outcome { std::string text; GenerationStats stats; std::string finish; std::string matched; std::string error; std::uint64_t output_tokens = 0;
        std::vector<std::uint32_t> token_ids; bool observed = false;
        std::optional<double> measured_first_token_ms;
        std::optional<RepetitionReport> repetition;
        const char* closure_reason = "off";
        Json scores = Json::array(), answer_scores = Json::array();
        std::shared_ptr<const ConstraintSpec> constraint; std::string reasoning; std::shared_ptr<GenerationOutput> family; bool streamed_tools = false;
        std::string power; };  // shared power receipt, built once in drive() from the execution span; empty: none
    Outcome drive(const std::shared_ptr<GenerationTicket>& ticket, const std::vector<std::string>& stops,
        const std::function<bool(const std::string&)>& on_text, const std::function<bool()>& client_alive,
        const std::function<bool()>& idle = {}, std::shared_ptr<const ConstraintSpec> spec = {},
        const std::function<bool(const std::vector<ChatSplitter::Delta>&)>& on_delta = {},
        const std::function<void(const Json&, bool)>& on_score = {}) {
        Outcome out;
        out.constraint = spec;
        out.family = ticket->output();
        bool reasoning = spec && spec->starts_in_reasoning;
        if (on_delta || on_text) ticket->track_visibility();
        const auto publish_text = [&](const std::string& text) {
            if (!on_text || text.empty()) return true;
            if (!on_text(text)) return false;
            ticket->visible_delta();
            return true;
        };
        // One named vector per delta: no temporary list outlives its use.
        const auto emit_delta = [&](ChatSplitter::Delta delta) {
            std::vector<ChatSplitter::Delta> one;
            one.push_back(std::move(delta));
            if (!on_delta(one)) return false;
            ticket->visible_delta();
            return true;
        };
        const auto emit = [&](const std::string& text) {
            if (reasoning) out.reasoning += text; else out.text += text;
            return !on_delta || text.empty() || emit_delta({reasoning, text});
        };
        StopFilter filter(stops);
        std::optional<StopFilter> reasoning_filter;
        if (out.family) reasoning_filter.emplace(stops);
        Utf8StreamDecoder utf8;
        bool stopped = false;
        const auto family_reasoning = [&](const std::string& text) {
            if (text.empty()) return;
            out.reasoning += text;
            if (on_delta && !emit_delta({true, text})) { ticket->cancel(); stopped = true; }
        };
        const auto family_content = [&](const std::string& text) {
            if (text.empty()) return;
            out.text += text;
            const bool ok = on_delta ? emit_delta({false, text}) : publish_text(text);
            if (!ok) { ticket->cancel(); stopped = true; }
        };
        const auto family_deltas = [&] {
            if (!out.family) return;
            for (auto& delta : out.family->drain()) {
                if (stopped) continue;
                // Frame order: each stop filter holds back the tail that could still become a stop string. A frame
                // of the other kind ends that tail (a stop string never spans two frames), so it is emitted before
                // the new frame's text: at most one filter holds text at any time, here and at the final flush.
                if (!delta.reasoning.empty()) {
                    family_content(filter.finish());
                    if (stopped) continue;
                    family_reasoning(reasoning_filter->push(delta.reasoning));
                    if (reasoning_filter->matched()) { out.matched = reasoning_filter->match(); ticket->cancel(); stopped = true; }
                    if (stopped) continue;
                }
                if (!delta.content.empty()) family_reasoning(reasoning_filter->finish());
                if (stopped) continue;
                family_content(filter.push(delta.content));
                if (filter.matched()) { out.matched = filter.match(); ticket->cancel(); stopped = true; }
                if (!stopped && delta.tool_calls.size() && on_delta) {
                    // Flush visible text before the structured event; the family
                    // supplies parsed calls, while this drain owns delivery.
                    family_reasoning(reasoning_filter->finish());
                    if (!stopped) family_content(filter.finish());
                    if (!stopped && !emit_delta({false,"",delta.tool_calls})) {ticket->cancel();stopped=true;}
                    if (!stopped) out.streamed_tools=true;
                }
            }
        };
        for (bool done = false; !done;) {
            if (client_alive && !client_alive()) ticket->cancel();
            // once cancelled, wait for the engine's finish (or tokens) rather than waking at once on the cancellation
            const auto tokens = ticket->wait(std::chrono::milliseconds(200), done, !ticket->cancelled());
            family_deltas();
            for (const auto id : tokens) {
                if (out.family) { out.token_ids.push_back(id); continue; }  // the family presents the text; the IDs stay the shared answer
                if (config.timed_completion_envelope && !(spec && spec->logprobs)) {
                    out.token_ids.push_back(id);
                    if ((on_text || on_delta) && !is_stop_token(id) && !stopped) {
                        const auto text = filter.push(utf8.push(tokenizer->token_bytes(id)));
                        if (!text.empty()) { out.text += text; if (!publish_text(text)) { ticket->cancel(); stopped = true; } }
                    }
                    continue;
                }
                if (stopped) break;
                ++out.output_tokens;
                out.token_ids.push_back(id);
                if (spec && spec->logprobs) {
                    TokenScore score;
                    { std::lock_guard lock(spec->scores->mutex); score = spec->scores->tokens.at(out.token_ids.size() - 1); }
                    if (!is_stop_token(id)) { auto value = score_json(score); out.scores.push(value); if (!reasoning) out.answer_scores.push(value); if (on_score) on_score(value, reasoning); }
                }
                if (spec && (spec->program || spec->thinking)) {
                    if (std::find(spec->eos_ids.begin(), spec->eos_ids.end(), id) != spec->eos_ids.end()) { stopped = true; break; }
                    if (reasoning && spec->end_thinking_id == id) {
                        if (!emit(utf8.flush())) { ticket->cancel(); stopped = true; }
                        reasoning = false; continue;
                    }
                    if (!emit(utf8.push(tokenizer->token_bytes(id)))) { ticket->cancel(); stopped = true; }
                    continue;
                }
                if (spec && reasoning && spec->end_thinking_id == id) reasoning = false;
                if (is_stop_token(id)) { stopped = true; break; }
                const auto text = filter.push(utf8.push(tokenizer->token_bytes(id)));
                if (!text.empty()) {
                    out.text += text;
                    if (!publish_text(text)) { ticket->cancel(); stopped = true; }
                }
                if (filter.matched()) { out.matched = filter.match(); ticket->cancel(); stopped = true; }
            }
            if (client_alive && !client_alive()) ticket->cancel();
            if (!done && !ticket->cancelled() && idle && !idle()) ticket->cancel();
        }
        if (out.family && out.family->finish_tokens) out.family->finish_tokens();
        family_deltas();
        if (out.family) {
            // Only the last frame can still hold a tail. Use the same delivery and cancellation rules as above.
            if (!stopped) family_reasoning(reasoning_filter->finish());
            if (!stopped) family_content(filter.finish());
        } else if (spec && (spec->program || spec->thinking)) { if (!emit(utf8.flush())) ticket->cancel(); }
        else if (!out.matched.size()) {
            const auto tail = filter.push(utf8.flush()) + filter.finish();
            if (!tail.empty()) { out.text += tail; (void)publish_text(tail); }
        }
        if (config.timed_completion_envelope && !on_text && !on_delta) {
            auto visible = out.token_ids;
            visible.erase(std::remove_if(visible.begin(), visible.end(), [&](auto id) { return is_stop_token(id); }), visible.end());
            out.text = tokenizer->decode(visible, true);
        }
        if (api_request_scope) api_request_scope->terminal();
        out.stats = ticket->stats();
        if (api_request_scope && api_request_scope->thinking_guard)
            out.closure_reason = static_cast<const ThinkingLoopGuard&>(*api_request_scope->thinking_guard).closure_reason();
        if (spec && spec->thinking && out.stats.constraint) {
            if (!out.stats.constraint->forced_ids.empty()) out.closure_reason = "budget";
            else if (out.stats.constraint->phase == "answer" &&
                     std::string_view(out.closure_reason) == "off") out.closure_reason = "natural";
        }
        out.measured_first_token_ms = ticket->measured_first_token_ms();
        if (out.family || config.timed_completion_envelope) out.output_tokens = out.stats.generated_tokens;
        out.observed = ticket->observed();
        out.error = ticket->error();
        if (spec && !out.stats.constraint) {
            auto v = initial_verdict(*spec); v.phase = reasoning ? "reasoning" : "answer";
            if (out.stats.finish == "cancelled" && out.error.empty()) { v.status = "incomplete"; v.reason = "cancelled"; }
            else {
                v.status = "failed";
                v.reason = out.error.empty() ? "constraint_failure" : "execution_failure";
                if (out.error.empty()) out.error = "engine omitted terminal constraint verdict";
            }
            out.stats.constraint = std::move(v);
        }
        if (spec && out.stats.constraint->status == "failed" && out.error.empty()) out.error = "constraint selection failed";
        // A stream gets the receipt the ring holds now: its terminal chunk never waits for a closing sample.
        out.power = power_receipt(out, power::Sampler::now_ns(), !on_text && !on_delta);
        out.finish = out.family && out.matched.empty() ? out.stats.finish : !out.matched.empty() ? "stop" : out.stats.finish == "stop" ? "stop" : out.stats.finish == "cancelled" ? "cancelled" : "length";
        // The ticket has been drained. Draft proposals and rolled-back rows
        // never enter this stream, even on cancellation or a partial accept.
        if (api_request_scope && api_request_scope->loop_guard == RepetitionMode::observe)
            out.repetition = observe_repetition(out.token_ids, out.text, api_request_scope->structured_output);
        return out;
    }

    std::shared_ptr<GenerationTicket> submit(std::vector<std::uint32_t> prompt, std::uint32_t max_tokens, const ResolvedSampling& sampling,
        const Json& body, std::uint32_t stable_prefix = 0, std::shared_ptr<const ConstraintSpec> spec = {},
        std::shared_ptr<GenerationContext> context = {}, std::vector<std::uint32_t> message_starts = {},
        std::uint32_t session_anchor = 0, bool thinking = false) {
        const levers::RequestScope lever_scope(*queue.request_levers(), levers::RequestScope::Layer::startup);
        if (prompt.size() < config.minimum_prompt_tokens)
            throw ApiError(400, "invalid_request_error", "prompt requires at least " +
                std::to_string(config.minimum_prompt_tokens) + " tokens", "prompt");
        if (sampling.requested_sample && !engine_samples && config.sampling_policy == "reject")
            throw ApiError(400, "invalid_request_error", "sampling is refused on this server (sampling policy reject): send temperature 0 and no top_k, top_p or min_p", "temperature");
        (void)bool_or(body, "return_token_ids", false); // reject malformed presentation before admission
        const bool trace_emissions = bool_or(body, "return_token_emissions", false);
        if (api_request_scope) {
            auto& scope = *api_request_scope;
            if (const auto* options = body.find("strix"); options && options->is_object()) {
                if (const auto* guard = options->find("loop_guard")) {
                    try {
                        scope.loop_guard = repetition_mode(guard->is_string() ? guard->as_string() : "");
                    } catch (const std::invalid_argument& error) {
                        throw ApiError(400, "invalid_request_error", error.what(), "strix.loop_guard");
                    }
                    scope.structured_output = (spec && spec->program) || body.find("tools") || body.find("response_format");
                }
            }
            scope.observation.request_id = current_request_id;
            scope.observation.route = scope.request.path == "/v1/chat/completions" ? "chat.completions" :
                scope.request.path == "/v1/completions" ? "completions" : scope.request.path == "/v1/messages" ? "messages" : "responses";
            scope.observation.time = unix_now();
            scope.observation.stream = bool_or(body, "stream", false);
            scope.observation.prompt_tokens = prompt.size();
            if (config.timed_completion_envelope) {
                scope.observation.completion_id = std::string(scope.observation.route == "completions" ? "cmpl-" : scope.observation.route == "messages" ? "msg_" : scope.observation.route == "responses" ? "resp_" : "chatcmpl-") + std::to_string(++chat_sequence);
                if (current_request_id.empty()) scope.connection->writer->add_response_header("X-Request-Id", scope.observation.completion_id);
            }
        }
        GenerationJob job;
        job.trace_emissions = trace_emissions;
        job.family_context = std::move(context);
        job.constraint = std::move(spec);
        if (api_request_scope) {
            std::size_t block_bytes = kDefaultPrefixRouteBlockBytes;
            const auto block_hdr = api_request_scope->request.header(kPrefixBlockBytesHeader);
            if (!block_hdr.empty()) {
                std::size_t parsed_block = 0;
                const auto* begin = block_hdr.data();
                const auto* end = begin + block_hdr.size();
                const auto res = std::from_chars(begin, end, parsed_block, 10);
                if (res.ec == std::errc{} && res.ptr == end &&
                    parsed_block >= kMinPrefixRouteBlockBytes && parsed_block <= kMaxPrefixRouteBlockBytes) {
                    block_bytes = parsed_block;
                }
            }
            const std::string_view raw_body = api_request_scope->request.body;
            Json raw_parsed;
            const Json* route_json = &body;
            if (!raw_body.empty()) {
                try {
                    raw_parsed = parse_json(raw_body);
                } catch (const std::exception&) {
                    raw_parsed = Json{};
                }
                route_json = &raw_parsed;
            }
            job.prefix_route_chains = prefix_route_chains_from_json(
                *route_json, raw_body, block_bytes, kMaxPrefixRouteChainsPerRequest);
            job.prefix_route_chains_tracked = true;
        }
        if (const auto* policy = body.find("state_cache")) {
            const auto* retain = policy->is_object() ? policy->find("retain") : nullptr;
            if (!retain || !retain->is_bool())
                throw ApiError(400, "invalid_request_error", "state_cache must be an object with boolean retain", "state_cache");
            job.cache_retention = retain->as_bool() ? CacheRetention::retain : CacheRetention::no_store;
        }
        job.prompt = std::move(prompt);
        if (api_media && api_media->table) job.embeds = api_media->table; // resolves the virtual ids of this prompt
        job.stable_prefix = stable_prefix;
        job.prefix_intermediate_limit = config.prefix_intermediate_limit;
        job.message_starts = std::move(message_starts);
        job.session_anchor = session_anchor;  // cleared below unless the job is a named-session turn
        job.max_tokens = max_tokens;
        job.stop_tokens = config.stop_tokens;
        job.sampling = sampling;
        if (config.thinking_loop_guard && thinking) {
            const auto* options = body.find("strix");
            const auto* mode = options ? options->find("think_loop_guard") : nullptr;
            const auto* cap = options ? options->find("max_thinking_tokens") : nullptr;
            if (const auto* t = body.find("thinking"); !cap && t && t->is_object()) cap = t->find("budget_tokens");
            if (mode && (!mode->is_string() || (mode->as_string() != "off" && mode->as_string() != "on")))
                throw ApiError(400, "invalid_request_error", "expected on or off", "strix.think_loop_guard");
            const auto limit = cap && cap->is_number() ? exact_integer(cap->number_source()).value_or(0) : 0;
            if (job.constraint && job.constraint->thinking) cap = nullptr;  // hard policy owns its explicit cap
            if (cap && (!limit || limit > UINT32_MAX || (mode && mode->as_string() == "off")))
                throw ApiError(400, "invalid_request_error", "expected a positive budget with guard enabled", "strix.max_thinking_tokens");
            const auto end = tokenizer->find(config.reasoning_end_marker);
            if ((!mode || mode->as_string() != "off") && end != tokenizer->eos_token() &&
                thinking_closure_usable(*tokenizer, job.stop_tokens, config.reasoning_end_marker)) {
                const auto budget = job.constraint && job.constraint->thinking ?
                    job.constraint->thinking->reasoning_limit :
                    effort_budget(max_tokens, request_effort(body), static_cast<unsigned>(limit));
                unsigned threshold = 3;
                if (const auto* field = options ? options->find("recheck_threshold") : nullptr) {
                    const auto n = field->is_number() ? exact_integer(field->number_source()) : std::nullopt;
                    if (!n || *n == 1 || *n > 100)
                        throw ApiError(400, "invalid_request_error", "expected 0 (off) or 2..100", "strix.recheck_threshold");
                    threshold = static_cast<unsigned>(*n);
                }
                auto guard = make_thinking_guard(tokenizer, end, budget, loop_metrics, job.stop_tokens, threshold, thinking_guard_policy());
                if (api_request_scope) api_request_scope->thinking_guard = guard;
                job.sampling.history = std::move(guard);
            }
        }
        if (config.session_error_envelope && config.sessions_enabled) {
            if (const auto* session = body.find("session")) {
                if (!session->is_string()) throw SessionApiError(400,"invalid_request","session must be a string");
                try { (void)session_command("POST", "/v1/sessions/"+session->as_string()+"/park", ""); }
                catch (const SessionApiError&) { throw SessionApiError(400,"invalid_request","invalid session id"); }
                job.session = session->as_string();
            }
        }
        if (const auto* session = body.find("session"); (config.sessions_enabled || config.full_history_sessions) &&
            !config.session_error_envelope && session && !session->is_null()) {
            if (!session->is_string() || session->as_string().empty() || session->as_string().size() > 128)
                throw ApiError(400, "invalid_request_error", "session requires a valid string id", "session");
            const auto& id = session->as_string();
            if (!std::all_of(id.begin(), id.end(), [](unsigned char c) {
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '-' || c == '_';
            })) throw ApiError(400, "invalid_request_error", "invalid session id", "session");
            if (config.full_history_sessions) job.cache_conversation = id;
            else job.session_id = id;
            if (!job.session_id.empty() && sampling.temperature > 0.0)
                throw ApiError(400, "invalid_request_error", "sessions require greedy sampling", "temperature");
            if (!job.session_id.empty() && job.constraint)
                throw ApiError(400, "invalid_request_error", "sessions do not support constrained output", "session");
        }
        if (const auto* ngram = body.find("ngram_draft"); ngram && !ngram->is_null()) {
            if (!ngram->is_bool()) throw ApiError(400, "invalid_request_error", "ngram_draft must be a boolean", "ngram_draft");
            job.ngram_draft = ngram->as_bool();
        }
        if (const auto* depth = body.find("draft_depth_max"); depth && !depth->is_null()) {
            if (!depth->is_number() || depth->as_int() < 0 || depth->as_int() > 8)
                throw ApiError(400, "invalid_request_error", "draft_depth_max must be an integer in [0, 8]", "draft_depth_max");
            job.draft_depth_max = static_cast<std::uint32_t>(depth->as_int());
        }
        if (const auto* rows = body.find("copy_rows"); rows && !rows->is_null()) {
            if (!rows->is_number() || rows->as_int() < 0 || rows->as_int() > 16)
                throw ApiError(400, "invalid_request_error", "copy_rows must be an integer in [0, 16]", "copy_rows");
            job.copy_rows = static_cast<std::uint32_t>(rows->as_int());
        }
        if (const auto* rows = body.find("window_rows"); rows && !rows->is_null()) {
            std::int64_t value = -1;
            try { value = rows->as_int(); }
            catch (const JsonError&) {
                throw ApiError(400, "invalid_request_error", "window_rows must be an integer in [0, 16]", "window_rows");
            }
            if (value < 0 || value > 16)
                throw ApiError(400, "invalid_request_error", "window_rows must be an integer in [0, 16]", "window_rows");
            job.window_rows = static_cast<std::uint32_t>(value);
        }
        if (const auto* tool = body.find("tool_draft"); tool && !tool->is_null()) {
            if (!tool->is_bool()) throw ApiError(400, "invalid_request_error", "tool_draft must be a boolean", "tool_draft");
            job.tool_draft = tool->as_bool();
        }
        if (const auto* peers = body.find("ngram_peers"); peers && !peers->is_null()) {
            if (!peers->is_bool()) throw ApiError(400, "invalid_request_error", "ngram_peers must be a boolean", "ngram_peers");
            job.ngram_peers = peers->as_bool();
        }
        if (!job.session_id.empty() && (job.ngram_draft.value_or(false) || job.tool_draft.value_or(false) ||
            job.ngram_peers.value_or(false) || job.draft_depth_max || job.copy_rows || job.window_rows))
            throw ApiError(400, "invalid_request_error", "session mode requires its fixed draft policy; request draft overrides are unsupported");
        if (job.session_id.empty()) job.session_anchor = 0;
        if (api_request_scope) {
            job.client_gone = [connection = api_request_scope->connection] { return connection->gone(); };
            if (config.prepare_job) family_call([&] { config.prepare_job(api_request_scope->request, body, job); });
            job.cluster_lease = api_request_scope->cluster_lease;
        }
        if (api_request_scope) api_request_scope->attempted = true;
        std::shared_ptr<GenerationTicket> ticket;
        SkeletonMode mode = SkeletonMode::off;
        bool plan_v2 = false;
        PlanClassHint plan_class = PlanClassHint::auto_select;
        std::string planner_url;
        std::string planner_model;
        std::size_t max_units = 0;
        if (api_request_scope) {
            auto value = api_request_scope->request.header("x-strix-skeleton");
            const auto* options = body.find("strix");
            const auto* field = options ? options->find("skeleton") : nullptr;
            if (field) {
                if (!field->is_string() || field->as_string().empty() ||
                    (!value.empty() && value != field->as_string()))
                    throw ApiError(400, "invalid_request_error", "expected one consistent skeleton mode", "strix.skeleton");
                value = field->as_string();
            }
            if (value == "on") mode = SkeletonMode::on;
            else if (value == "auto") mode = SkeletonMode::automatic;
            else if (!value.empty() && value != "off") throw ApiError(400, "invalid_request_error", "expected auto, on or off", "strix.skeleton");

            auto plan_value = api_request_scope->request.header("x-strix-skeleton-plan");
            const auto* plan_field = options ? options->find("plan") : nullptr;
            if (plan_field) {
                if (!plan_field->is_string() || plan_field->as_string().empty() ||
                    (!plan_value.empty() && plan_value != plan_field->as_string()))
                    throw ApiError(400, "invalid_request_error", "expected one consistent skeleton plan version", "strix.plan");
                plan_value = plan_field->as_string();
            }
            if (plan_value == "v2") plan_v2 = true;
            else if (!plan_value.empty() && plan_value != "v1")
                throw ApiError(400, "invalid_request_error", "expected v1 or v2", "strix.plan");

            const auto* plan_class_field = options ? options->find("plan_class") : nullptr;
            if (plan_class_field && !plan_class_field->is_null()) {
                if (!plan_class_field->is_string())
                    throw ApiError(400, "invalid_request_error", "expected auto, list or code", "strix.plan_class");
                const auto& pc = plan_class_field->as_string();
                if (pc == "auto") plan_class = PlanClassHint::auto_select;
                else if (pc == "list") plan_class = PlanClassHint::list;
                else if (pc == "code") plan_class = PlanClassHint::code;
                else throw ApiError(400, "invalid_request_error", "expected auto, list or code", "strix.plan_class");
            }

            const auto* planner_url_field = options ? options->find("planner_url") : nullptr;
            if (planner_url_field && !planner_url_field->is_null()) {
                if (!planner_url_field->is_string() || planner_url_field->as_string().empty())
                    throw ApiError(400, "invalid_request_error", "expected non-empty string", "strix.planner_url");
                planner_url = planner_url_field->as_string();
                if (const auto err = validate_api_planner_url(planner_url, config.allow_remote_planner, config.planner_url);
                    !err.empty()) {
                    throw ApiError(400, "invalid_request_error", err, "strix.planner_url");
                }
            } else if (mode != SkeletonMode::off && !config.planner_url.empty()) {
                planner_url = config.planner_url;
                if (const auto err = validate_api_planner_url(planner_url, /*allow_remote=*/true, config.planner_url);
                    !err.empty()) {
                    throw ApiError(500, "server_error", "misconfigured server planner_url: " + err);
                }
            }

            const auto* planner_model_field = options ? options->find("planner_model") : nullptr;
            if (planner_model_field && !planner_model_field->is_null()) {
                if (!planner_model_field->is_string() || planner_model_field->as_string().empty())
                    throw ApiError(400, "invalid_request_error", "expected non-empty string", "strix.planner_model");
                planner_model = planner_model_field->as_string();
            }

            const auto* max_units_field = options ? options->find("max_units") : nullptr;
            if (max_units_field && !max_units_field->is_null()) {
                const auto parsed = unsigned_integer(
                    *max_units_field, "strix.max_units", SkeletonOrchestrator::kMaxRequestUnits);
                if (parsed < 2U) {
                    throw ApiError(400, "invalid_request_error",
                        "expected integer in [2, " + std::to_string(SkeletonOrchestrator::kMaxRequestUnits) + "]",
                        "strix.max_units");
                }
                max_units = static_cast<std::size_t>(parsed);
            }
        }
        // A stateful session, structured decoder or family parser owns a
        // single continuation. Preserve its original admission and output.
        std::uint32_t effective_skeleton_slots = config.http_slots;
        if (mode != SkeletonMode::off && config.skeleton_branch_dispatch) {
            const std::uint32_t cluster_slots = config.skeleton_cluster_slots_provider
                ? config.skeleton_cluster_slots_provider()
                : config.skeleton_cluster_slots;
            if (cluster_slots > effective_skeleton_slots) effective_skeleton_slots = cluster_slots;
        }
        if (mode != SkeletonMode::off) {
            api_request_scope->skeleton_requested = mode == SkeletonMode::on ? "on" : "auto";
            auto& reason = api_request_scope->skeleton_decline;
            if (effective_skeleton_slots < 2) reason = "slots";
            else if (body.find("tools")) reason = "tools";
            else if (!job.session_id.empty() || !job.cache_conversation.empty() || !job.session.empty() ||
                     body.find("session")) reason = "session";
            else if (job.constraint || body.find("response_format")) reason = "constraint";
            else if (job.output && !job.output->skeleton_safe) reason = "output";
            else if (job.family_context && !job.family_context->skeleton_safe()) reason = "family_context";
            else if (job.embeds) reason = "embeds";
            else if (job.trace_emissions) reason = "trace";
            else if (job.prompt_tail) reason = "prompt_tail";
            else if (max_tokens < 2U * SkeletonOrchestrator::kMinSectionTokens + 1U) reason = "budget";
            else if (mode == SkeletonMode::automatic &&
                     !SkeletonOrchestrator::should_parallelize(mode, last_user_text(body), max_tokens)) reason = "classifier";
        }
        if (mode != SkeletonMode::off && api_request_scope->skeleton_decline.empty()) {
            ticket = std::make_shared<GenerationTicket>();
            if (job.output) ticket->attach_output(job.output);
            const auto ceiling = request_context_ceiling ? std::min(context_tokens, request_context_ceiling) : context_tokens;
            const std::size_t effective_max_sections = max_units != 0U
                ? max_units
                : (config.skeleton_max_sections != 0U
                    ? std::min<std::size_t>(effective_skeleton_slots, config.skeleton_max_sections)
                    : 0U);
            SkeletonOrchestrator runner{queue, *tokenizer, ceiling, effective_skeleton_slots,
                                        thinking ? config.reasoning_end_marker : std::string{}, &api_request_scope->thinking_guard,
                                        config.planner_max_tokens, mode, effective_max_sections, plan_v2, engine_samples, plan_class,
                                        std::move(planner_url), std::move(planner_model), {}, config.skeleton_max_shell_bytes,
                                        config.skeleton_branch_dispatch};
            if (!runner.remote_planner && !runner.planner_url.empty()) {
                runner.remote_planner = [](std::string_view url, std::string_view model,
                                           std::string_view user_prompt, std::string_view planner_prompt,
                                           std::uint32_t sot_max_tokens) -> RemotePlanReply {
                    RemotePlannerConfig cfg;
                    cfg.url = std::string(url);
                    cfg.model = std::string(model);
                    cfg.max_tokens = sot_max_tokens;
                    auto res = strix::serve::call_remote_planner(cfg, user_prompt, planner_prompt);
                    return RemotePlanReply{res.ok, std::move(res.content), std::move(res.error),
                                           res.completion_tokens, res.elapsed_ms};
                };
            }
            api_request_scope->skeleton_context = job.family_context;
            api_request_scope->skeleton_worker = std::jthread(
                [runner, ticket, job = std::move(job), id = current_request_id] {
                    runner.run(job, *ticket, id);
                });
        } else {
            ticket = queue.submit(std::move(job));
        }
        if (!ticket) {
            if (api_request_scope) {
                api_request_scope->observation.refused = true;
                api_request_scope->observation.observed = observe_armed();
                api_request_scope->observation.error = "queue full";
            }
            if (config.timed_completion_envelope) throw ApiError(503, "server_error", "queue full", {}, {}, {}, "1");
            if (queue.draining()) throw ApiError(503, "server_error", "the server is draining", {}, {}, {}, "1");
            throw ApiError(429, "rate_limit_error", "the request queue is full", {}, {}, {}, "1");
        }
        if (api_request_scope) api_request_scope->ticket = ticket;
        return ticket;
    }

    void queue_headers(HttpResponseWriter& response, const GenerationTicket& ticket) const {
        if (!config.http_slots) return;
        response.add_response_header("X-Strix-Http-Slots", std::to_string(config.http_slots));
        response.add_response_header("X-Strix-Queue-Position", std::to_string(ticket.submitted_queue_position()));
    }

    Json usage_json(const Outcome& o) const {
        Json usage = Json::object();
        usage.set("prompt_tokens", Json(o.stats.prompt_tokens));
        usage.set("completion_tokens", Json(o.output_tokens));
        usage.set("total_tokens", Json(o.stats.prompt_tokens + o.output_tokens));
        Json details = Json::object();
        details.set("cached_tokens", Json(o.stats.cached_tokens + o.stats.imported_tokens));  // not prefilled for this request
        if (config.timed_completion_envelope) details.set("cached_tokens", Json(o.stats.cached_tokens));
        if (!config.compact_chat_envelope || config.timed_completion_envelope) usage.set("prompt_tokens_details", std::move(details));
        if (!config.compact_chat_envelope && !config.timed_completion_envelope && o.stats.constraint && o.stats.constraint->reasoning_tokens > 0U) {
            Json cdetails = Json::object();
            cdetails.set("reasoning_tokens", Json(static_cast<std::uint64_t>(o.stats.constraint->reasoning_tokens)));
            usage.set("completion_tokens_details", std::move(cdetails));
        }
        return usage;
    }
    // Shared power receipt of a finished request, over the span the queue stamped on its stats (execution begin and
    // end). drive() builds it once; the response and the status record both print that text. `observed_ns` is when
    // drive() saw the job finished: the end of the span only for an engine that finishes its ticket unstamped.
    static std::string power_receipt(const Outcome& o, std::int64_t observed_ns, bool wait) {
        if (!power::process_sampler() || !o.error.empty()) return {};
        const auto computed = o.stats.prompt_tokens - std::min(o.stats.prompt_tokens, o.stats.cached_tokens + o.stats.imported_tokens);
        const auto end = o.stats.exec_end_ns ? o.stats.exec_end_ns : observed_ns;
        const auto begin = o.stats.exec_begin_ns ? o.stats.exec_begin_ns
            : end - static_cast<std::int64_t>((std::max(o.stats.prefill_ms, 0.0) + std::max(o.stats.decode_ms, 0.0)) * 1e6);
        return power::block_json(power::execution_block(begin, end, o.stats.decode_ms, computed, o.output_tokens, wait));
    }
    Json timing_data(const std::string& note, const Outcome* o = nullptr) const {
        auto data = api_request_scope ? api_request_scope->observation.terminal.timings : Json::object();
        if (!note.empty()) data.set("sampling_note", Json(note));
        if (o && data.is_object() && !o->power.empty()) data.set("power", parse_json(o->power));
        // Shared route receipt of the request window on this rank: launches and rows by kernel family, bypasses with reasons.
        if (o && data.is_object() && api_request_scope && ::strix::route::enabled())
            data.set("route", parse_json(::strix::route::json(::strix::route::delta(::strix::route::snapshot(), api_request_scope->route_start), "request", false)));
        return data;
    }
    static void add_guard_receipt(Json& envelope, const RepetitionReport& report) {
        const auto* existing = envelope.find("strix");
        Json extension = existing && existing->is_object() ? Json(existing->as_object()) : Json::object();
        extension.set("loop_guard", report.json());
        envelope.set("strix", std::move(extension));
    }
    void completion_data(Json& out, const Outcome& o, const Json& body, const std::string& note, bool timings = true) const {
        if (timings) out.set("timings", timing_data(note, &o));
        if (bool_or(body, "return_token_ids", false)) {
            Json ids = Json::array();
            for (auto id : o.token_ids) ids.push(Json(static_cast<std::uint64_t>(id)));
            Json extension = Json::object(); extension.set("token_ids", std::move(ids)); out.set("strix", std::move(extension));
        }
        if (o.repetition) add_guard_receipt(out, *o.repetition);
        if (skeleton_requested()) {
            const auto* extension = out.find("strix");
            out.set("strix", with_extensions(extension ? *extension : Json::object(), &o.stats));
        }
    }
    std::string completion_id(std::string_view prefix) {
        if (config.timed_completion_envelope && api_request_scope) return api_request_scope->observation.completion_id;
        return config.compact_chat_envelope ? std::string(prefix)+std::to_string(++chat_sequence) : random_id(prefix);
    }
    std::string public_finish(const Outcome& o) const {
        return o.finish == "cancelled" ? "stop" : o.finish;
    }
    void execution_error(const Outcome& o, const Json& body) const {
        if (config.session_error_envelope && named_session(body)) throw session_failure(o.error);
        throw ApiError(o.stats.error_status ? o.stats.error_status : config.timed_completion_envelope ? 400 : 500,
            config.timed_completion_envelope ? "invalid_request_error" : "server_error", o.error, "", o.stats.error_code);
    }
    // "return_token_ids": true adds the generated token IDs (stop token included) for exactness checks.
    // The per-request timing split every engine already measures (GenerationStats), under `timings`.
    static Json request_timings_json(const Outcome& o) {
        const auto& st = o.stats;
        const std::uint64_t reused = st.cached_tokens + st.imported_tokens;
        const std::uint64_t computed = st.prompt_tokens - std::min(st.prompt_tokens, reused);
        Json t = Json::object();
        t.set("queue_ms", Json(st.queue_ms));
        t.set("prompt_n", Json(st.prompt_tokens));
        t.set("cache_n", Json(reused));
        t.set("prompt_ms", Json(st.prefill_ms));
        t.set("prompt_per_second", Json(st.prefill_ms > 0 ? 1000.0 * static_cast<double>(computed) / st.prefill_ms : 0.0));
        t.set("predicted_n", Json(o.output_tokens));
        t.set("predicted_ms", Json(st.decode_ms));
        t.set("predicted_per_second", Json(st.decode_ms > 0 ? 1000.0 * static_cast<double>(o.output_tokens) / st.decode_ms : 0.0));
        return t;
    }
    static void request_declines_json(Json& out, const GenerationStats& stats) { set_declined_levers(out, stats.declined); }
    Json engine_json(const Outcome& o, const std::string& note, const Json& body) const { return with_extensions(engine_json_text(o, note, body), &o.stats); }
    Json engine_json_text(const Outcome& o, const std::string& note, const Json& body) const {
        Json e = Json::object();
        if (o.stats.emission_trace) {
            Json trace = Json::object(), events = Json::array();
            trace.set("clock", Json("steady_ns"));
            trace.set("includes_stop_tokens", Json(true));
            for (const auto& event : o.stats.token_emissions) {
                Json pair = Json::array();
                pair.push(Json(event.steady_ns));
                pair.push(Json(event.count));
                events.push(std::move(pair));
            }
            trace.set("events", std::move(events));
            e.set("token_emissions", std::move(trace));
        }
        if (bool_or(body, "return_token_ids", false)) {
            Json ids = Json::array();
            for (const auto id : o.token_ids) ids.push(Json(static_cast<std::int64_t>(id)));
            e.set("token_ids", std::move(ids));
        }
        e.set("sampling", Json(o.stats.sampling));
        if (!note.empty()) e.set("note", Json(note));
        e.set("queue_ms", Json(o.stats.queue_ms));
        e.set("prefill_ms", Json(o.stats.prefill_ms));
        e.set("decode_ms", Json(o.stats.decode_ms));
        e.set("decode_tokens_per_second", Json(o.stats.decode_ms > 0 ? 1000.0 * static_cast<double>(o.stats.generated_tokens) / o.stats.decode_ms : 0.0));
        e.set("mtp_cycles", Json(o.stats.cycles));
        e.set("mtp_accepted", Json(o.stats.accepted));
        e.set("mtp_proposed", Json(o.stats.proposed));
        e.set("ngram_rows", Json(o.stats.ngram_rows));
        e.set("ngram_accepted", Json(o.stats.ngram_accepted));
        if (o.stats.tool_rows) { e.set("tool_rows", Json(o.stats.tool_rows)); e.set("tool_accepted", Json(o.stats.tool_accepted)); }
        if (o.stats.source_shadow || o.stats.frame_cycles) {
            Json d = Json::array();
            for (const auto v : {o.stats.source_shadow, o.stats.source_scored, o.stats.source_right, o.stats.frame_cycles, o.stats.frame_shadow})
                d.push(Json(v));
            e.set("draft_sources", std::move(d)); // [shadow, scored, right rows, frame cycles, frame shadows]
        }
        for (const auto& [name, value] : o.stats.engine_extra) {
            if (name == "skeleton_fallback_reason" || name == "skeleton_plan_class") e.set(name, Json(value));
            else e.set(name, parse_json(value));
        }
        if (config.thinking_loop_guard || config.numeric_reasoning_effort || (o.constraint && o.constraint->thinking))
            e.set("closure_reason", Json(o.closure_reason));
        if (o.repetition) e.set("loop_guard", o.repetition->json());
        set_declined_levers(e, o.stats.declined);
        if (o.constraint && o.stats.constraint) selection_json(e, *o.constraint, *o.stats.constraint, o.stats.sampling == "sampling-v1");
        return e;
    }
    // The applied policy: alone at the start of a stream (o == nullptr), after the engine members at its end.
    Json receipt(const Outcome* o, const std::string& note, const Json& body, std::uint32_t limit, const ResolvedSampling& resolved, std::shared_ptr<const ConstraintSpec> spec = {}) const {
        return with_extensions(receipt_text(o, note, body, limit, resolved, std::move(spec)), o ? &o->stats : nullptr);
    }
    Json receipt_text(const Outcome* o, const std::string& note, const Json& body, std::uint32_t limit, const ResolvedSampling& resolved, std::shared_ptr<const ConstraintSpec> spec = {}) const {
        if (spec && !config.stream_receipts) {
            Json out = Json::object();
            selection_json(out, *spec, o && o->stats.constraint ? *o->stats.constraint : initial_verdict(*spec), resolved.temperature > 0.0);
            if (o && (config.thinking_loop_guard || spec->thinking))
                out.set("closure_reason", Json(o->closure_reason));
            if (o) request_declines_json(out, o->stats);
            if (o && o->repetition) out.set("loop_guard", o->repetition->json());
            if (!note.empty()) out.set("note", Json(note));
            return out;
        }
        if (o && o->family && !o->family->receipt.is_null()) {
            // A family that states its own receipt keeps every member of it; the members every server answers the same
            // way (requested token IDs, timings and declines) come from the shared schema, never twice.
            if (!o->family->receipt.is_object()) return o->family->receipt;
            Json out(o->family->receipt.as_object());  // a copy: Json containers share storage
            const auto shared = engine_json_text(*o, note, body);
            for (const char* key : {"token_ids", "loop_guard", "closure_reason", "queue_ms", "prefill_ms", "decode_ms", "decode_tokens_per_second", "declined"})
                if (const auto* value = shared.find(key); value && !out.find(key)) out.set(key, *value);
            return out;
        }
        auto out = o ? engine_json(*o, note, body) : Json::object();
        if (spec && !o) selection_json(out, *spec, initial_verdict(*spec), resolved.temperature > 0.0);
        if (!note.empty()) out.set("note", Json(note));
        const bool requested_sample = resolved.requested_sample;
        out.set("sampling_requested", Json(requested_sample ? "sample" : "greedy"));
        const auto selection = spec ? spec : o ? o->constraint : nullptr;
        const std::string effective = resolved.temperature > 0.0 ? "sample" :
            selection && selection->transform.active() ? "greedy-logit-transform-v1" : "greedy";
        out.set("sampling_effective", Json(effective));
        out.set("filters", resolved.filters);
        if (resolved.temperature > 0.0) {
            out.set("seed", Json(resolved.seed));
            out.set("seed_source", Json(resolved.seed_source));
        }
        out.set("max_tokens_effective", Json(static_cast<std::uint64_t>(limit)));
        const auto* requested = body.find("max_completion_tokens");
        if (!requested || requested->is_null()) requested = body.find("max_tokens");
        out.set("max_tokens_requested", requested && !requested->is_null() ? *requested : Json(static_cast<std::uint64_t>(config.default_max_tokens)));
        Json stream = Json::object(); stream.set("enabled", Json(bool_or(body, "stream", false)));
        stream.set("keepalive_seconds", Json(keepalive_seconds(body))); stream.set("receipts", Json(config.stream_receipts));
        if (const auto* options = body.find("stream_options"); options && options->is_object())
            stream.set("include_usage", Json(bool_or(*options, "include_usage", false)));
        Json progress = Json::object();
        progress.set("interval_seconds", Json(progress_seconds(body)));
        progress.set("engine_reports", Json(config.engine_progress));
        stream.set("progress", std::move(progress));
        out.set("stream", std::move(stream));
        // Shared route receipt of the request window on this rank (counters and fingerprint).
        if (o && api_request_scope && ::strix::route::enabled())
            out.set("route", parse_json(::strix::route::json(::strix::route::delta(::strix::route::snapshot(), api_request_scope->route_start), "request", false)));
        return out;
    }
    Json tool_entry(const Json* name, std::string arguments, const Json* id = nullptr) const {
        Json function = Json::object();
        Json entry = Json::object();
        if (name) {
            function.set("name", *name);
            entry.set("id", config.compact_chat_envelope && id ? *id : Json(random_id("call_")));
            entry.set("type", Json("function"));
        }
        function.set("arguments", Json(std::move(arguments)));
        entry.set("function", std::move(function));
        return entry;
    }
    Json tool_calls_json(const Json& calls) const {
        Json out = Json::array();
        for (const auto& call : calls.as_array())
            out.push(tool_entry(call.find("name"), call.find("arguments")->dump(), call.find("id")));
        return out;
    }

    AssistantOutput parsed_output(const Outcome& o, const ChatPrompt& prompt) const {
        if (o.constraint && (o.constraint->program || o.constraint->thinking)) return parsed_turn(o, prompt);
        auto parsed = parsed_turn(o, prompt);
        if (prompt.tools_off) {
            const std::string_view marker = o.family && o.family->tool_frames_parsed
                ? std::string_view{} : std::string_view(withheld_marker(prompt));
            withhold_tool_calls(parsed, marker);
        }
        return parsed;
    }
    // The marker the stream splitter holds the text from: with tool_choice "none" the family's withhold marker.
    const std::string& withheld_marker(const ChatPrompt& prompt) const {
        return prompt.tools_off && !config.tools_off_marker.empty() ? config.tools_off_marker : config.tool_call_marker;
    }
    AssistantOutput parsed_turn(const Outcome& o, const ChatPrompt& prompt) const {
        if (o.family) {
            auto parsed = o.family->parsed;
            parsed.content = o.text; parsed.reasoning = o.reasoning;
            if (!o.matched.empty()) { parsed.tool_calls=Json::array(); parsed.call_complete.clear(); parsed.unfinished_call=false; }
            return parsed;
        }
        if (o.constraint && (o.constraint->program || o.constraint->thinking)) { AssistantOutput p; p.content = o.text; p.reasoning = o.reasoning; p.tool_calls = Json::array(); return p; }
        return config.output_parser ? config.output_parser(o.text, prompt.thinking, prompt.tools) : parse_assistant_output(o.text, prompt.thinking, prompt.tools);
    }
    static std::string response_status(const Outcome& o) {
        if (!o.error.empty() || (o.stats.constraint && o.stats.constraint->status == "failed")) return "failed";
        if (o.constraint && (o.constraint->program || o.constraint->thinking) && o.stats.constraint) return o.stats.constraint->status == "complete" ? "completed" : "incomplete";
        return o.finish == "length" ? "incomplete" : "completed";
    }

    // Named sessions perform their capture admission on the engine owner thread. Keep
    // headers uncommitted until that check passes (or the request finishes in error).
    void stream_admission(const std::shared_ptr<GenerationTicket>& ticket, const Json& body,
        HttpResponseWriter& response, const char* type) {
        const auto* session = body.find("session");
        if (config.session_error_envelope || !config.sessions_enabled || !session || session->is_null()) return;
        while (!ticket->wait_admission(std::chrono::milliseconds(100))) {
            if (response.client_gone()) { ticket->cancel(); return; }
        }
        const auto error = ticket->error();
        if (!error.empty()) {
            const auto stats = ticket->stats();
            throw ApiError(stats.error_status ? stats.error_status : 500, type, error, "", stats.error_code);
        }
    }
    bool named_session(const Json& body) const {
        const auto* session = body.find("session");
        return config.sessions_enabled && session && session->is_string() && !session->as_string().empty();
    }
    static Json stream_error(const Outcome& outcome, bool messages = false) {
        Json detail = Json::object();
        detail.set("message", Json(outcome.error));
        detail.set("type", Json(messages ? "api_error" : "server_error"));
        detail.set("status", Json(outcome.stats.error_status ? outcome.stats.error_status : 500));
        detail.set("code", outcome.stats.error_code.empty() ? Json() : Json(outcome.stats.error_code));
        Json error = Json::object();
        if (messages) error.set("type", Json("error"));
        error.set("error", std::move(detail));
        return error;
    }

    static void require_one_candidate(const Json& body) {
        for (const char* key : {"n", "best_of"}) {
            const auto* value = body.find(key);
            if (!value || value->is_null()) continue;
            if (value->is_number() && value->as_double() == 1.0) continue;
            const std::string field(key);
            throw ApiError(400, "invalid_request_error", value->is_number() && value->as_double() > 1.0 ?
                field + " > 1 is not supported; send " + field + " = 1" : field + " must be 1", field);
        }
    }

    void chat_completions(HttpResponseWriter& response, const Json& request_body, bool direct_chat) {
        ApiMediaGuard media_guard;
        const Json& body = media_in(request_body, media::Api::chat_completions);
        require_one_candidate(body);
        const auto prompt = chat_prompt(body);
        std::string note;
        const auto sampling_params = sampling(body, note, true);
        const auto stops = stop_strings(body.find("stop"));
        const bool stream = bool_or(body, "stream", false);
        const auto interval = keepalive_seconds(body);
        const auto progress_interval = progress_seconds(body);
        bool include_usage = false;
        if (const auto* options = body.find("stream_options"); options && options->is_object()) include_usage = bool_or(*options, "include_usage", false);
        const auto limit = max_tokens(body, prompt.tokens.size());
        const auto spec = constraint(body, prompt, sampling_params, stops, limit);
        const auto initial_receipt = config.stream_receipts || spec ? receipt(nullptr, note, body, limit, sampling_params, spec) : Json();
        auto ticket = submit(prompt.tokens, limit, sampling_params, body, prompt.stable_prefix, spec, prompt.context,
                             std::move(prompt.message_starts), prompt.session_anchor, prompt.thinking);
        queue_headers(response, *ticket);
        const auto id = completion_id(config.chat_id_prefix);
        const auto created = unix_now();
        RecentRequest entry{id, "chat.completions", "ok", created};
        if (!stream) {
            auto outcome = drive(ticket, stops, {}, [&] { return !response.client_gone(); }, {}, spec);
            if (!outcome.error.empty()) {
                if (config.timed_completion_envelope) execution_error(outcome, body);
                ApiError error(outcome.stats.error_status ? outcome.stats.error_status : 500,
                    outcome.stats.error_status == 429 ? "rate_limit_error" : "server_error",
                    outcome.error, "", outcome.stats.error_code);
                if (spec && outcome.stats.constraint) {
                    error.strix = Json::object();
                    selection_json(error.strix, *spec, *outcome.stats.constraint, sampling_params.temperature > 0.0);
                }
                throw error;
            }
            const auto parsed = parsed_output(outcome, prompt);
            Json message = Json::object();
            message.set("role", Json("assistant"));
            message.set("content", !config.compact_chat_envelope && parsed.content.empty() && parsed.tool_calls.size() ? Json() : Json(sanitize_utf8(parsed.content)));
            if ((prompt.thinking || outcome.family || (config.timed_completion_envelope && !parsed.reasoning.empty())) && (!config.compact_chat_envelope || !parsed.reasoning.empty())) message.set("reasoning_content", Json(sanitize_utf8(parsed.reasoning)));
            std::string finish = public_finish(outcome);
            if (parsed.tool_calls.size()) { message.set("tool_calls", tool_calls_json(parsed.tool_calls)); if (finish == "stop") finish = "tool_calls"; }
            Json choice = Json::object();
            choice.set("index", Json(0));
            choice.set("message", std::move(message));
            if (!config.compact_chat_envelope || (spec && spec->logprobs)) choice.set("logprobs", spec && spec->logprobs ? chat_scores(outcome.scores) : Json());
            choice.set("finish_reason", Json(finish));
            Json out = Json::object();
            out.set("id", Json(id)); out.set("object", Json("chat.completion")); out.set("created", Json(created));
            out.set("model", Json(config.model_id));
            Json choices = Json::array(); choices.push(std::move(choice));
            out.set("choices", std::move(choices));
            out.set("usage", usage_json(outcome));
            if (!config.compact_chat_envelope) out.set("system_fingerprint", Json("strix-" + outcome.stats.sampling));
            if (config.timed_completion_envelope) completion_data(out, outcome, body, note);
            else out.set("strix", (config.stream_receipts ? receipt(&outcome, note, body, limit, sampling_params) : engine_json(outcome, note, body)));
            if (config.request_timings && !config.timed_completion_envelope) out.set("timings", request_timings_json(outcome));
            // Publish before the reply is visible on a different connection (e.g. GET /api/status).
            finish_entry(entry, outcome);
            response.send(200, "application/json", out.dump());
            return;
        }
        stream_admission(ticket, body, response, "server_error");
        if (!response.begin_stream(200, "text/event-stream", config.timed_completion_envelope ? Headers{{"Cache-Control","no-cache"}} : Headers{})) { ticket->cancel(); return; }
        StreamWriter writer{response, interval, progress_interval};
        bool first_chunk = true;
        Json final_receipt;
        Json pending_scores = Json::array();
        const auto chunk = [&](Json delta, const Json& finish) {
            if (config.compact_chat_envelope && !config.timed_completion_envelope && first_chunk && finish.is_null()) {
                Json ordered=Json::object();ordered.set("role","assistant");
                for(const auto& [key,value]:delta.as_object())ordered.set(key,value);
                delta=std::move(ordered);
            }
            Json choice = Json::object();
            choice.set("index", Json(0));
            choice.set("delta", std::move(delta));
            if (!config.compact_chat_envelope || (spec && spec->logprobs)) choice.set("logprobs", spec && spec->logprobs ? chat_scores(pending_scores) : Json());
            pending_scores = Json::array();
            choice.set("finish_reason", finish);
            Json out = Json::object();
            out.set("id", Json(id)); out.set("object", Json("chat.completion.chunk")); out.set("created", Json(created));
            out.set("model", Json(config.model_id));
            Json choices = Json::array(); choices.push(std::move(choice));
            out.set("choices", std::move(choices));
            if (config.timed_completion_envelope && !finish.is_null() && api_request_scope) {
                // Terminal data and IDs are supplied below after the common drain.
                for (const auto& [key,value] : final_receipt.as_object()) out.set(key,value);
            }
            if ((config.stream_receipts || spec) && ((!config.compact_chat_envelope && first_chunk) || !finish.is_null()))
                out.set("strix", first_chunk && !config.compact_chat_envelope ? initial_receipt : final_receipt);
            if (!finish.is_null() && !config.stream_receipts && !spec && !config.timed_completion_envelope &&
                final_receipt.is_object() && (final_receipt.find("skeleton") || final_receipt.find("loop_guard") || final_receipt.find("closure_reason")))
                out.set("strix", final_receipt);
            first_chunk = false;
            return writer.write("data: " + out.dump() + "\n\n");
        };
        bool stream_started = false;
        const auto start_stream = [&] {
            if (stream_started) return true;
            stream_started = true;
            Json first = Json::object(); first.set("role", Json("assistant")); first.set("content", Json(""));
            return chunk(std::move(first), Json());
        };
        if (!config.compact_chat_envelope) start_stream();  // existing default event after headers
        std::optional<ToolCallStream> tool_stream;
        if (direct_chat && tool_deltas_eligible && !prompt.tools_off && prompt.tools.size() &&
            !spec && !ticket->output()) tool_stream.emplace();
        ChatSplitter splitter(prompt.thinking, config.reasoning_end_marker, withheld_marker(prompt), tool_stream.has_value());
        const auto send_tools = [&](std::span<const ToolCallStream::Part> parts) {
            for (const auto& part : parts) {
                Json name = part.name ? Json(*part.name) : Json();
                auto call = tool_entry(part.name ? &name : nullptr, part.arguments);
                call.set("index", Json(static_cast<std::uint64_t>(part.index)));
                Json calls = Json::array(); calls.push(std::move(call));
                Json delta = Json::object(); delta.set("tool_calls", std::move(calls));
                if (!chunk(std::move(delta), Json())) return false;
            }
            return true;
        };
        std::int64_t streamed_tool_index=0;
        const auto send_deltas = [&](const std::vector<ChatSplitter::Delta>& deltas) {
            if (!config.compact_chat_envelope && !start_stream()) return false;
            for (const auto& d : deltas) {
                Json delta = Json::object();
                if (d.tool_calls.size() && prompt.tools_off) continue;
                if (d.tool_calls.size()) {
                    auto calls=tool_calls_json(d.tool_calls);
                    for(auto& call:calls.as_array())call.set("index",Json(streamed_tool_index++));
                    delta.set("tool_calls",std::move(calls));
                } else delta.set(d.reasoning ? "reasoning_content" : "content", Json(sanitize_utf8(d.text)));
                if (!chunk(std::move(delta), Json())) return false;
            }
            return true;
        };
        auto outcome = drive(ticket, stops, [&](const std::string& text) {
                if (!config.timed_completion_envelope || prompt.tools_off) {
                    if (!send_deltas(splitter.push(text))) return false;
                    return !tool_stream || !splitter.saw_tools() || send_tools(tool_stream->push(splitter.tool_text(), prompt.tools));
                }
                std::vector<ChatSplitter::Delta> one;
                one.push_back(ChatSplitter::Delta{false,text});
                return send_deltas(one); },
            [&] { return !response.client_gone(); }, [&] { return writer.idle(*ticket); }, spec, send_deltas, [&](const Json& score, bool) { pending_scores.push(score); });
        if (!config.timed_completion_envelope && named_session(body) && !outcome.error.empty()) {
            auto error = stream_error(outcome);
            if (config.stream_receipts || spec) error.set("strix", receipt(&outcome, note, body, limit, sampling_params, spec));
            writer.write("data: " + error.dump() + "\n\n");
            response.end_stream();
            finish_entry(entry, outcome);
            return;
        }
        if ((!config.timed_completion_envelope || prompt.tools_off) && !outcome.family && (!spec || (!spec->program && !spec->thinking))) send_deltas(splitter.finish());
        if (prompt.tools_off && outcome.error.empty()) if (const auto held = parsed_output(outcome, prompt).withheld; !held.empty()) send_deltas({{false, held}});
        std::string finish = public_finish(outcome);
        std::size_t closed_calls = 0;
        if (tool_stream && splitter.saw_tools() && outcome.error.empty()) {
            closed_calls = tool_stream->completed();
            const auto parsed = parsed_output(outcome, prompt);
            const auto tail = tool_stream->finish(parsed.tool_calls);
            if (!tail) outcome.error = "streamed tool calls differ from the final assistant parse";
            else {
                if (!send_tools(*tail)) { response.end_stream(); finish_entry(entry, outcome); return; }
                if (parsed.tool_calls.size() && finish == "stop") finish = "tool_calls";
            }
        }
        if (!outcome.error.empty()) {
            Json error = Json::object();
            Json detail = Json::object(); detail.set("message", Json(outcome.error)); detail.set("type", Json("server_error"));
            error.set("error", std::move(detail));
            if (config.session_error_envelope && named_session(body)) { const auto failure=session_failure(outcome.error); error=session_error(failure.code,outcome.error); }
            if (spec) error.set("strix", receipt(&outcome, note, body, limit, sampling_params, spec));
            writer.write("data: " + error.dump() + "\n\n");
            // A failed stream ends with its error event: no finish_reason chunk, which a client would read as a
            // complete (or merely truncated) answer.
            writer.write("data: [DONE]\n\n");response.end_stream();finish_entry(entry,outcome);return;
        }
        if ((!tool_stream && splitter.saw_tools()) || (outcome.family && !outcome.streamed_tools && outcome.family->parsed.tool_calls.size())) {
            const auto parsed = parsed_output(outcome, prompt);
            if (parsed.tool_calls.size()) {
                auto calls = tool_calls_json(parsed.tool_calls);
                std::int64_t index = 0;
                for (auto& call : calls.as_array()) call.set("index", Json(index++));
                Json delta = Json::object();
                delta.set("tool_calls", std::move(calls));
                chunk(std::move(delta), Json());
                if (finish == "stop") finish = "tool_calls";
            }
        }
        if (config.stream_receipts || spec) final_receipt = receipt(&outcome, note, body, limit, sampling_params, spec);
        else if (skeleton_requested()) final_receipt = engine_json(outcome, note, body);
        else if (outcome.repetition) final_receipt = Json::Object{{"loop_guard", outcome.repetition->json()}};
        if (config.thinking_loop_guard && !spec && !config.stream_receipts) {
            if (!final_receipt.is_object()) final_receipt = Json::object();
            final_receipt.set("closure_reason", Json(outcome.closure_reason));
        }
        if (config.timed_completion_envelope) { final_receipt = Json::object(); completion_data(final_receipt, outcome, body, note); }
        if (config.stream_receipts && tool_stream) {
            Json events = Json::object();
            events.set("identity", Json(std::string(ToolCallStream::identity)));
            events.set("early_names", Json(static_cast<std::uint64_t>(tool_stream->early_names())));
            events.set("closed_before_finish", Json(static_cast<std::uint64_t>(closed_calls)));
            events.set("calls", Json(static_cast<std::uint64_t>(tool_stream->completed())));
            final_receipt.set("chat_tool_deltas", std::move(events));
        }
        chunk(Json::object(), Json(finish));
        if (include_usage) {
            Json out = Json::object();
            out.set("id", Json(id)); out.set("object", Json("chat.completion.chunk")); out.set("created", Json(created));
            out.set("model", Json(config.model_id)); out.set("choices", Json::array());
            out.set("usage", usage_json(outcome));
            if (config.timed_completion_envelope) completion_data(out, outcome, body, note, false);
            else if (!config.compact_chat_envelope) out.set("strix", (config.stream_receipts ? receipt(&outcome, note, body, limit, sampling_params) : engine_json(outcome, note, body)));
            if (config.request_timings && !config.timed_completion_envelope) out.set("timings", request_timings_json(outcome));
            writer.write("data: " + out.dump() + "\n\n");
        }
        writer.write("data: [DONE]\n\n");
        response.end_stream();
        finish_entry(entry, outcome);
    }

    // ---- stateless Responses ----
    Json responses_to_chat(const Json& request) const {
        const auto reject = [](const std::string& param, const std::string& message) {
            throw ApiError(400, "invalid_request_error", message, param);
        };
        Json body = Json::object();  // a null member is an absent one (the format's nullable fields)
        for (const auto& [key, value] : request.as_object()) if (!value.is_null()) body.set(key, value);
        if (const auto* v = body.find("previous_response_id"); v && !v->is_null()) reject("previous_response_id", "response history is not supported");
        if (body.find("conversation")) reject("conversation", "conversations are not supported");
        if (bool_or(body, "store", false)) reject("store", "stored responses are not supported");
        if (bool_or(body, "background", false)) reject("background", "background responses are not supported");
        if (const auto* v = body.find("include"); v && !v->is_null()) {
            if (!v->is_array()) reject("include", "include must be an array");
            for (const auto& value : v->as_array()) if (!value.is_string() || value.as_string() != "message.output_text.logprobs") reject("include", "unsupported include");
        }
        if (const auto* v = body.find("truncation"); v && !v->is_null() && !(v->is_string() && v->as_string() == "disabled"))
            reject("truncation", "only truncation disabled is supported (a prompt that does not fit is refused)");
        if (const auto* v = body.find("max_tool_calls"); v && !v->is_null()) reject("max_tool_calls", "max_tool_calls is not supported");
        require_one_candidate(body);
        if (const auto* text = body.find("text")) {
            if (!text->is_object()) reject("text.format", "text.format must be {type:text}");
            if (const auto* verbosity = text->find("verbosity"); verbosity && !verbosity->is_null() &&
                    !(verbosity->is_string() && verbosity->as_string() == "medium"))
                reject("text.verbosity", "text.verbosity other than medium is not supported");
            if (const auto* format = text->find("format"); format && format->is_object())
                if (const auto* type = format->find("type"); type && type->is_string() && type->as_string() == "text" && format->size() != 1U)
                    reject("text.format", "text format must be {type:text}");
        }
        Json chat = Json::object();
        for (const auto& [key, value] : body.as_object())
            if (key != "input" && key != "tools" && key != "tool_choice" && key != "instructions" && key != "reasoning") chat.set(key, value);
        if (const auto* max = body.find("max_output_tokens")) chat.set("max_tokens", *max);
        if (const auto* reasoning = body.find("reasoning")) {
            if (!reasoning->is_object()) reject("reasoning", "reasoning must be an object");
            for (const char* key : {"summary", "generate_summary"})
                if (const auto* v = reasoning->find(key); v && !v->is_null())
                    reject(std::string("reasoning.") + key, "reasoning summaries are not supported (the reply carries the reasoning text itself)");
            if (const auto* effort = reasoning->find("effort"); effort && !effort->is_null()) {
                if (!effort->is_string() && !effort->is_number()) reject("reasoning.effort", "expected an effort name or integer 1..100");
                chat.set("reasoning_effort", *effort);
            }
        }
        if (const auto* choice = body.find("tool_choice")) {
            if (!choice->is_string() || (choice->as_string() != "auto" && choice->as_string() != "none"))
                reject("tool_choice", "required and named tool_choice are not yet supported");
            chat.set("tool_choice", *choice);
        }
        if (const auto* tools = body.find("tools")) {
            if (!tools->is_array()) reject("tools", "tools must be an array");
            Json converted = Json::array();
            for (std::size_t i = 0; i < tools->size(); ++i) {
                const auto& tool = tools->as_array()[i];
                const auto param = "tools[" + std::to_string(i) + "]";
                const auto* type = tool.find("type");
                if (!type || !type->is_string() || type->as_string() != "function") reject(param + ".type", "only function tools are supported");
                if (const auto* strict = tool.find("strict"); strict && !strict->is_null()) {
                    if (!strict->is_bool()) reject(param + ".strict", "strict must be a boolean");
                    if (strict->as_bool()) reject(param + ".strict", "strict tools are not yet supported");
                }
                const auto* name = tool.find("name");
                if (!name || !name->is_string()) reject(param + ".name", "function name must be a string");
                Json function = Json::object();
                for (const auto& [key, value] : tool.as_object())
                    if (key == "name" || key == "description" || key == "parameters" || key == "strict") function.set(key, value);
                Json t = Json::object(); t.set("type", Json("function")); t.set("function", std::move(function)); converted.push(std::move(t));
            }
            chat.set("tools", std::move(converted));
        }
        const auto text_parts = [&](const Json& value, const std::string& param, bool reasoning) {
            if (value.is_string()) return value.as_string();
            if (!value.is_array()) reject(param, "content must be text or an array of text parts");
            std::string text;
            for (const auto& part : value.as_array()) {
                if (auto placed = media_text(part)) { text += *placed; continue; }
                const auto* type = part.find("type"); const auto* t = part.find("text");
                if (!type || !type->is_string() || !t || !t->is_string()) reject(param, "only plaintext parts are supported");
                const auto& kind = type->as_string();
                if (kind != "input_text" && kind != "output_text" && !(reasoning && (kind == "reasoning_text" || kind == "summary_text" || kind == "text")))
                    reject(param, "unsupported text part type " + kind);
                text += t->as_string();
            }
            return text;
        };
        Json messages = Json::array();
        const auto message = [](const std::string& role, const std::string& text) {
            Json m = Json::object(); m.set("role", Json(role)); m.set("content", Json(text)); return m;
        };
        if (const auto* instructions = body.find("instructions")) {
            if (!instructions->is_string()) reject("instructions", "instructions must be a string");
            messages.push(message("system", instructions->as_string()));
        }
        const auto* input = body.find("input");
        if (!input) reject("input", "input is required");
        std::set<std::string> calls, outputs;
        std::string pending_reasoning;
        bool has_reasoning = false;
        if (input->is_string()) messages.push(message("user", input->as_string()));
        else if (input->is_array()) for (std::size_t i = 0; i < input->size(); ++i) {
            const auto& item = input->as_array()[i];
            const auto param = "input[" + std::to_string(i) + "]";
            if (!item.is_object()) reject(param, "input items must be objects");
            const auto* type = item.find("type");
            if (type && !type->is_string()) reject(param + ".type", "item type must be a string");
            const auto kind = type ? type->as_string() : "message";
            if (kind == "reasoning") {
                const auto* content = item.find("content");
                const auto* summary = item.find("summary");
                std::string plaintext;
                if (content) plaintext = text_parts(*content, param + ".content", true);
                if (plaintext.empty() && summary) plaintext = text_parts(*summary, param + ".summary", true);
                if ((!content && !summary) || (plaintext.empty() && item.find("encrypted_content")))
                    reject(param, "encrypted-only reasoning is not supported");
                pending_reasoning += plaintext;
                has_reasoning = true;
                continue;
            }
            Json m;
            if (kind == "message") {
                const auto* role = item.find("role"); const auto* content = item.find("content");
                if (!role || !role->is_string() || (role->as_string() != "user" && role->as_string() != "system" &&
                        role->as_string() != "developer" && role->as_string() != "assistant")) reject(param + ".role", "unsupported message role");
                if (!content) reject(param + ".content", "message content is required");
                m = message(role->as_string(), text_parts(*content, param + ".content", false));
            } else if (kind == "function_call" || kind == "function_call_output") {
                const auto* call_id = item.find("call_id");
                if (!call_id || !call_id->is_string() || call_id->as_string().empty()) reject(param + ".call_id", "call_id must be a non-empty string");
                const auto& id = call_id->as_string();
                if (kind == "function_call") {
                    if (!calls.insert(id).second) reject(param + ".call_id", "duplicate call_id");
                    const auto* name = item.find("name"); const auto* args = item.find("arguments");
                    if (!name || !name->is_string()) reject(param + ".name", "function name must be a string");
                    if (!args || !args->is_string()) reject(param + ".arguments", "arguments must be a string");
                    Json function = Json::object(); function.set("name", *name); function.set("arguments", *args);
                    Json call = Json::object(); call.set("id", *call_id); call.set("type", Json("function")); call.set("function", std::move(function));
                    // calls after an assistant message (or after another call) belong to that assistant turn, as in chat
                    if (!has_reasoning && messages.size() > 0U) {
                        auto& last = messages.as_array().back();
                        if (last.find("role")->as_string() == "assistant") {
                            Json tool_calls = last.find("tool_calls") ? *last.find("tool_calls") : Json::array();
                            tool_calls.push(std::move(call)); last.set("tool_calls", std::move(tool_calls));
                            continue;
                        }
                    }
                    Json tool_calls = Json::array(); tool_calls.push(std::move(call));
                    m = message("assistant", ""); m.set("tool_calls", std::move(tool_calls));
                } else {
                    if (!calls.count(id) || !outputs.insert(id).second) reject(param + ".call_id", "unresolved or duplicate call_id");
                    const auto* output = item.find("output");
                    // a list is a media-bearing output (serve::media wrote its canonical parts); text stays a string
                    const bool listed = output && output->is_array() && api_media && !api_media->items.empty();
                    if (!output || (!output->is_string() && !listed)) reject(param + ".output", "function output must be a string");
                    m = message("tool", listed ? text_parts(*output, param + ".output", false) : output->as_string()); m.set("tool_call_id", *call_id);
                }
            } else reject(param + ".type", "unsupported input item type " + kind);
            if (has_reasoning && m.find("role")->as_string() == "assistant") {
                m.set("reasoning_content", Json(pending_reasoning)); pending_reasoning.clear(); has_reasoning = false;
            }
            messages.push(std::move(m));
        } else reject("input", "input must be a string or an array");
        if (has_reasoning) reject("input", "reasoning must precede an assistant message");
        chat.set("messages", std::move(messages));
        return chat;
    }

    void responses(const HttpRequest&, HttpResponseWriter& response, const Json& request_body) {
        ApiMediaGuard media_guard;
        const Json& body = media_in(request_body, media::Api::responses);
        const auto chat = responses_to_chat(body);
        const auto prompt = chat_prompt(chat);
        std::string note;
        const auto params = sampling(chat, note);
        const auto stops = stop_strings(chat.find("stop"));
        const bool stream = bool_or(chat, "stream", false);
        const auto interval = keepalive_seconds(chat);
        const auto progress_interval = progress_seconds(chat);
        const auto limit = max_tokens(chat, prompt.tokens.size());
        const auto spec = constraint(body, prompt, params, stops, limit, true);
        auto ticket = submit(prompt.tokens, limit, params, chat, prompt.stable_prefix, spec, prompt.context,
                             std::move(prompt.message_starts), prompt.session_anchor, prompt.thinking);
        queue_headers(response, *ticket);
        const auto id = config.timed_completion_envelope ? completion_id("resp_") : random_id("resp_");
        const auto created = unix_now();
        RecentRequest entry{id, "responses", "ok", created};
        Json answer_scores = Json::array(), pending_scores = Json::array();
        const auto part = [&](bool reasoning, const std::string& text) {
            Json p = Json::object(); p.set("type", Json(reasoning ? "reasoning_text" : "output_text")); p.set("text", Json(sanitize_utf8(text)));
            if (!reasoning) { p.set("annotations", Json::array()); p.set("logprobs", answer_scores); }
            return p;
        };
        const auto item = [&](bool reasoning, const std::string& text, const std::string& item_id, const std::string& status) {
            Json out = Json::object(); out.set("type", Json(reasoning ? "reasoning" : "message")); out.set("id", Json(item_id));
            if (reasoning) out.set("summary", Json::array());
            else { out.set("role", Json("assistant")); out.set("status", Json(status)); }
            Json content = Json::array(); content.push(part(reasoning, text)); out.set("content", std::move(content)); return out;
        };
        const auto envelope = [&](const Outcome* run, Json output, const std::string& status) {
            static const Outcome none;
            const Outcome& o = run ? *run : none;
            Json out = Json::object(); out.set("id", Json(id)); out.set("object", Json("response")); out.set("created_at", Json(created));
            out.set("status", Json(status)); out.set("model", Json(config.model_id)); out.set("output", std::move(output));
            for (const char* echoed : {"instructions", "max_output_tokens", "temperature", "top_p"})
                if (const auto* v = body.find(echoed); v && !v->is_null()) out.set(echoed, *v);
            if (status == "incomplete") {  // the budget ran out, or a tool call was cut (stop string, end of sequence)
                Json d = Json::object(); d.set("reason", Json(o.stats.constraint ? o.stats.constraint->reason : o.finish == "length" ? "max_output_tokens" : "unfinished_tool_call"));
                out.set("incomplete_details", std::move(d));
            }
            if (status == "failed") { Json e = Json::object(); e.set("code", Json("server_error")); e.set("message", Json(o.error)); out.set("error", std::move(e)); }
            Json usage = Json::object(); usage.set("input_tokens", Json(o.stats.prompt_tokens));
            Json details = Json::object(); details.set("cached_tokens", Json(o.stats.cached_tokens + o.stats.imported_tokens));
            usage.set("input_tokens_details", std::move(details)); usage.set("output_tokens", Json(o.output_tokens));
            Json out_details = Json::object();
            if (o.stats.constraint)
                out_details.set("reasoning_tokens", Json(static_cast<std::uint64_t>(o.stats.constraint->reasoning_tokens)));
            usage.set("output_tokens_details", std::move(out_details)); usage.set("total_tokens", Json(o.stats.prompt_tokens + o.output_tokens));
            out.set("usage", std::move(usage)); out.set("strix", config.stream_receipts || spec ? receipt(run, note, chat, limit, params, spec) : engine_json(o, note, chat));
            if (run && config.timed_completion_envelope) out.set("timings", timing_data(note, &o));
            return out;
        };
        // a call whose frame did not close (cut by the budget, a stop string or EOS) is not marked completed
        const auto call_status = [](const AssistantOutput& parsed, std::size_t i) {
            return i < parsed.call_complete.size() && !parsed.call_complete[i] ? "incomplete" : "completed";
        };
        // an unclosed frame counts only when the request offered tools (else a literal marker is plain text)
        const bool offers_tools = prompt.tools.is_array() && prompt.tools.size() > 0U;
        const auto cut_call = [&](const AssistantOutput& parsed) {
            if (parsed.unfinished_call && offers_tools) return true;
            for (std::size_t i = 0; i < parsed.call_complete.size(); ++i) if (!parsed.call_complete[i]) return true;
            return false;
        };
        const auto function_item = [](const Json& call, const std::string& status) {
            Json out = Json::object(); out.set("type", Json("function_call")); out.set("id", Json(random_id("fc_")));
            out.set("call_id", Json(random_id("call_"))); out.set("name", *call.find("name"));
            out.set("arguments", Json(call.find("arguments")->dump())); out.set("status", Json(status)); return out;
        };
        if (!stream) {
            auto o = drive(ticket, stops, {}, [&] { return !response.client_gone(); }, {}, spec);
            if (!o.error.empty()) {
                ApiError error(o.stats.error_status ? o.stats.error_status : 500, "server_error", o.error, "", o.stats.error_code);
                if (spec && o.stats.constraint) {
                    error.strix = Json::object();
                    selection_json(error.strix, *spec, *o.stats.constraint, params.temperature > 0.0);
                }
                throw error;
            }
            answer_scores = o.answer_scores;
            const auto parsed = parsed_output(o, prompt);
            const std::string status = spec ? response_status(o) : o.finish == "length" || cut_call(parsed) ? "incomplete" : "completed";
            Json output = Json::array();
            if (!parsed.reasoning.empty()) output.push(item(true, parsed.reasoning, random_id("rs_"), status));
            output.push(item(false, parsed.content, random_id("msg_"), status));
            if (parsed.tool_calls.is_array()) for (std::size_t i = 0; i < parsed.tool_calls.size(); ++i)
                output.push(function_item(parsed.tool_calls.as_array()[i], call_status(parsed, i)));
            const auto reply = envelope(&o, std::move(output), status).dump();
            finish_entry(entry, o);
            response.send(200, "application/json", reply); return;
        }
        if (!response.begin_stream(200, "text/event-stream", config.timed_completion_envelope ? Headers{{"Cache-Control","no-cache"}} : Headers{})) { ticket->cancel(); return; }
        StreamWriter writer{response, interval, progress_interval};
        std::uint64_t sequence = 0;
        const auto event = [&](const std::string& type, Json data) {
            data.set("type", Json(type)); data.set("sequence_number", Json(sequence++));
            const bool ok = writer.write("event: " + type + "\ndata: " + data.dump() + "\n\n");
            if (!ok) ticket->cancel();
            return ok;
        };
        bool stream_started = false;
        const auto start_stream = [&] {
            if (stream_started) return true;
            stream_started = true;
            auto initial = envelope(nullptr, Json::array(), "in_progress");
            if (!config.stream_receipts && !spec) {
                Json copy = Json::object(); for (const auto& [key, value] : initial.as_object()) if (key != "strix") copy.set(key, value);
                initial = std::move(copy);
            }
            Json e = Json::object(); e.set("response", initial);
            if (!event("response.created", std::move(e))) return false;
            Json progress = Json::object(); progress.set("response", std::move(initial)); return event("response.in_progress", std::move(progress));
        };
        Json output = Json::array();
        bool open = false, open_reasoning = false, saw_message = false;
        std::string open_id, text;
        const auto fields = [&] {
            Json e = Json::object(); e.set("item_id", Json(open_id)); e.set("output_index", Json(output.size())); e.set("content_index", Json(0)); return e;
        };
        const auto close = [&](const std::string& status) {
            if (!open) return;
            const std::string kind = open_reasoning ? "response.reasoning_text" : "response.output_text";
            auto done = fields(); done.set("text", Json(sanitize_utf8(text)));
            if (!open_reasoning) done.set("logprobs", answer_scores);
            event(kind + ".done", std::move(done));
            auto p = fields(); p.set("part", part(open_reasoning, text)); event("response.content_part.done", std::move(p));
            auto complete = item(open_reasoning, text, open_id, status);
            auto e = fields(); e.set("item", complete); event("response.output_item.done", std::move(e));
            output.push(std::move(complete)); open = false;
        };
        const auto add = [&](bool reasoning) {
            open = true; open_reasoning = reasoning; saw_message = saw_message || !reasoning;
            open_id = random_id(reasoning ? "rs_" : "msg_"); text.clear();
            auto added = fields(); auto empty = item(reasoning, "", open_id, "in_progress"); empty.set("content", Json::array());
            added.set("item", std::move(empty)); event("response.output_item.added", std::move(added));
            auto p = fields(); p.set("part", part(reasoning, "")); event("response.content_part.added", std::move(p));
        };
        start_stream();  // the first event right after the headers, as before; keepalive comments follow it
        ChatSplitter splitter(prompt.thinking, config.reasoning_end_marker, withheld_marker(prompt));
        const auto deltas = [&](const std::vector<ChatSplitter::Delta>& values) {
            if (!start_stream()) return false;
            for (const auto& d : values) {
                if (d.tool_calls.size()) continue;
                if (open && open_reasoning != d.reasoning) close("completed");
                if (!open) add(d.reasoning);
                text += d.text;
                auto e = fields(); e.set("delta", Json(sanitize_utf8(d.text)));
                if (!d.reasoning) { e.set("logprobs", pending_scores); pending_scores = Json::array(); }
                if (!event(d.reasoning ? "response.reasoning_text.delta" : "response.output_text.delta", std::move(e))) return false;
            }
            return true;
        };
        auto o = drive(ticket, stops, [&](const std::string& t) { return deltas(splitter.push(t)); },
            [&] { return !response.client_gone(); }, [&] { return writer.idle(*ticket); }, spec, deltas, [&](const Json& score, bool reasoning_score) { if (!reasoning_score) { pending_scores.push(score); answer_scores.push(score); } });
        if (!o.family && (!spec || (!spec->program && !spec->thinking))) deltas(splitter.finish());
        // parsed whether or not the splitter saw a full marker: a frame cut inside its opening tag still counts
        const auto parsed = parsed_output(o, prompt);
        const std::string status = spec ? response_status(o) : !o.error.empty() ? "failed" : o.finish == "length" || cut_call(parsed) ? "incomplete" : "completed";
        // items end completed or incomplete; a failure is the response's status
        const std::string item_status = status == "completed" ? "completed" : "incomplete";
        if (!parsed.withheld.empty() && o.error.empty()) deltas({{false, parsed.withheld}});
        if (pending_scores.size()) deltas({{false, ""}});
        close(item_status);
        if (!saw_message && o.error.empty()) { add(false); close(item_status); }
        if (splitter.saw_tools() || (o.family && o.family->parsed.tool_calls.size())) {
            for (std::size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                auto complete = function_item(parsed.tool_calls.as_array()[i], call_status(parsed, i)); auto empty = parse_json(complete.dump()); empty.set("arguments", Json("")); empty.set("status", Json("in_progress"));
                Json e = Json::object(); e.set("output_index", Json(output.size())); e.set("item", std::move(empty)); event("response.output_item.added", std::move(e));
                const auto args = complete.find("arguments")->as_string();
                Json delta = Json::object(); delta.set("output_index", Json(output.size())); delta.set("item_id", *complete.find("id")); delta.set("delta", Json(args));
                event("response.function_call_arguments.delta", std::move(delta));
                Json done = Json::object(); done.set("output_index", Json(output.size())); done.set("item_id", *complete.find("id")); done.set("arguments", Json(args));
                event("response.function_call_arguments.done", std::move(done));
                Json end = Json::object(); end.set("output_index", Json(output.size())); end.set("item", complete); event("response.output_item.done", std::move(end)); output.push(std::move(complete));
            }
        }
        Json terminal = Json::object(); terminal.set("response", envelope(&o, std::move(output), status)); event("response." + status, std::move(terminal));
        response.end_stream(); finish_entry(entry, o);
    }

    // ---- completions ----
    void completions(const HttpRequest&, HttpResponseWriter& response, const Json& body) {
        const auto* prompt_value = body.find("prompt");
        if (!prompt_value) throw ApiError(400, "invalid_request_error", "prompt is required", "prompt");
        // One candidate and no insertion; numeric logprobs requests scores, including zero.
        require_one_candidate(body);
        if (const auto* v = body.find("suffix"); v && !v->is_null() && !(v->is_string() && v->as_string().empty()))
            throw ApiError(400, "invalid_request_error", "suffix is not supported by this server yet", "suffix");
        std::vector<std::uint32_t> prompt;
        const auto take_ids = [&](const Json& array) {
            for (const auto& id : array.as_array()) {
                if (!id.is_number() || id.as_int() < 0 || static_cast<std::uint64_t>(id.as_int()) >= tokenizer->vocab_size())
                    throw ApiError(400, "invalid_request_error", "prompt token IDs must be in the vocabulary", "prompt");
                prompt.push_back(static_cast<std::uint32_t>(id.as_int()));
            }
        };
        if (prompt_value->is_string()) prompt = tokenizer->encode(prompt_value->as_string(), true);
        else if (prompt_value->is_array() && prompt_value->size() == 1U && prompt_value->as_array()[0].is_string())
            prompt = tokenizer->encode(prompt_value->as_array()[0].as_string(), true);
        else if (prompt_value->is_array() && prompt_value->size() && prompt_value->as_array()[0].is_number()) take_ids(*prompt_value);
        else throw ApiError(400, "invalid_request_error", "prompt must be one string or one array of token IDs", "prompt");
        if (!config.timed_completion_envelope && prompt.empty()) throw ApiError(400, "invalid_request_error", "prompt is empty", "prompt");
        if (bool_or(body, "echo", false)) throw ApiError(400, "invalid_request_error", "echo is not supported", "echo");
        std::string note;
        const auto sampling_params = sampling(body, note);
        const auto stops = stop_strings(body.find("stop"));
        const bool stream = bool_or(body, "stream", false);
        bool include_usage = false;
        if (const auto* options = body.find("stream_options"); options && options->is_object()) include_usage = bool_or(*options, "include_usage", false);
        const auto interval = keepalive_seconds(body);
        const auto progress_interval = progress_seconds(body);
        const auto limit = max_tokens(body, prompt.size());
        const auto spec = selection_policy(body, {}, prompt, sampling_params, true);
        Json pending_scores = Json::array(); std::uint64_t text_offset = 0;
        const auto initial_receipt = config.stream_receipts || spec ? receipt(nullptr, note, body, limit, sampling_params, spec) : Json();
        auto ticket = submit(prompt, limit, sampling_params, body, 0, spec);
        queue_headers(response, *ticket);
        const auto id = config.timed_completion_envelope ? completion_id("cmpl-") : random_id("cmpl-");
        const auto created = unix_now();
        RecentRequest entry{id, "completions", "ok", created};
        bool first_chunk = true;
        const auto chunk = [&](const std::string& text, const Json& finish, bool final_usage, const Outcome* outcome) {
            Json choice = Json::object();
            choice.set("index", Json(0)); choice.set("text", Json(sanitize_utf8(text)));
            if (!config.timed_completion_envelope || (spec && spec->logprobs)) choice.set("logprobs", spec && spec->logprobs ? completion_scores(outcome && !stream ? outcome->scores : pending_scores, text_offset) : Json());
            pending_scores = Json::array(); choice.set("finish_reason", finish);
            Json out = Json::object();
            out.set("id", Json(id)); out.set("object", Json("text_completion")); out.set("created", Json(created));
            out.set("model", Json(config.model_id));
            Json choices = Json::array(); choices.push(std::move(choice));
            out.set("choices", std::move(choices));
            if (final_usage && outcome) { if (!stream || (!config.timed_completion_envelope && !include_usage)) out.set("usage", usage_json(*outcome)); if (config.timed_completion_envelope) completion_data(out,*outcome,body,note); else out.set("strix", (config.stream_receipts ? receipt(outcome, note, body, limit, sampling_params) : engine_json(*outcome, note, body))); }
            if (final_usage && outcome && config.request_timings && !config.timed_completion_envelope) out.set("timings", request_timings_json(*outcome));
            if (stream && (config.stream_receipts || spec) && first_chunk && !outcome) out.set("strix", initial_receipt);
            first_chunk = false;
            return out;
        };
        if (!stream) {
            auto outcome = drive(ticket, stops, {}, [&] { return !response.client_gone(); }, {}, spec);
            if (!outcome.error.empty()) execution_error(outcome, body);
            const auto reply = chunk(outcome.text, Json(public_finish(outcome)), true, &outcome).dump();
            finish_entry(entry, outcome);
            response.send(200, "application/json", reply);
            return;
        }
        stream_admission(ticket, body, response, "server_error");
        if (!response.begin_stream(200, "text/event-stream", config.timed_completion_envelope ? Headers{{"Cache-Control","no-cache"}} : Headers{})) { ticket->cancel(); return; }
        StreamWriter writer{response, interval, progress_interval};
        // with receipts: an empty first chunk carries the policy right after the headers (keepalive comments follow it)
        if (config.stream_receipts || spec) writer.write("data: " + chunk("", Json(), false, nullptr).dump() + "\n\n");
        auto outcome = drive(ticket, stops, [&](const std::string& text) {
            return writer.write("data: " + chunk(text, Json(), false, nullptr).dump() + "\n\n"); }, [&] { return !response.client_gone(); }, [&] { return writer.idle(*ticket); }, spec, {}, [&](const Json& score, bool) { pending_scores.push(score); });
        if (!config.timed_completion_envelope && named_session(body) && !outcome.error.empty()) {
            auto error = stream_error(outcome);
            if (config.stream_receipts || spec) error.set("strix", receipt(&outcome, note, body, limit, sampling_params, spec));
            writer.write("data: " + error.dump() + "\n\n");
            response.end_stream();
            finish_entry(entry, outcome);
            return;
        }
        if (!outcome.error.empty()) {
            // Every engine: a failed stream ends with its error event and no finish_reason chunk.
            Json detail=Json::object(); detail.set("message",Json(outcome.error)); detail.set("type",Json("server_error"));
            Json error=Json::object(); error.set("error",std::move(detail));
            if (config.session_error_envelope && named_session(body)) { const auto failure=session_failure(outcome.error); error=session_error(failure.code,outcome.error); }
            writer.write("data: "+error.dump()+"\n\n");
            writer.write("data: [DONE]\n\n");
            response.end_stream();
            finish_entry(entry, outcome);
            return;
        }
        writer.write("data: " + chunk("", Json(public_finish(outcome)), true, &outcome).dump() + "\n\n");
        if (include_usage) {
            Json out=Json::object(); out.set("id",Json(id)); out.set("object",Json("text_completion")); out.set("created",Json(created));
            out.set("model",Json(config.model_id)); out.set("choices",Json::array()); out.set("usage",usage_json(outcome));
            if (config.timed_completion_envelope) completion_data(out,outcome,body,note,false);
            writer.write("data: "+out.dump()+"\n\n");
        }
        writer.write("data: [DONE]\n\n");
        response.end_stream();
        finish_entry(entry, outcome);
    }

    // ---- Anthropic messages ----
    Json anthropic_to_chat(const Json& body, bool& thinking) const {
        Json messages = Json::array();
        if (const auto* system = body.find("system"); system && !system->is_null()) {
            std::string text;
            if (system->is_string()) text = system->as_string();
            else if (system->is_array()) for (const auto& block : system->as_array()) if (const auto* t = block.find("text"); t && t->is_string()) text += (text.empty() ? "" : "\n") + t->as_string();
            Json m = Json::object(); m.set("role", Json("system")); m.set("content", Json(text));
            messages.push(std::move(m));
        }
        const auto* input = body.find("messages");
        if (!input || !input->is_array() || input->size() == 0U) throw ApiError(400, "invalid_request_error", "messages must be a non-empty array", "messages");
        for (const auto& message : input->as_array()) {
            const auto* role = message.find("role");
            if (!role || !role->is_string()) throw ApiError(400, "invalid_request_error", "every message needs a role", "messages");
            const auto* content = message.find("content");
            if (content && content->is_string()) {
                Json m = Json::object(); m.set("role", *role); m.set("content", *content); messages.push(std::move(m));
                continue;
            }
            if (!content || !content->is_array()) throw ApiError(400, "invalid_request_error", "message content must be a string or an array", "messages");
            std::string text, reasoning;
            Json calls = Json::array();
            for (const auto& block : content->as_array()) {
                const auto* type = block.find("type");
                const auto kind = type && type->is_string() ? type->as_string() : std::string{};
                if (auto placed = media_text(block)) text += *placed;
                else if (kind == "text") { if (const auto* t = block.find("text"); t && t->is_string()) text += t->as_string(); }
                else if (kind == "thinking") { if (const auto* t = block.find("thinking"); t && t->is_string()) reasoning += t->as_string(); }
                else if (kind == "tool_use") {
                    Json function = Json::object();
                    function.set("name", block.find("name") ? *block.find("name") : Json(""));
                    function.set("arguments", block.find("input") ? *block.find("input") : Json::object());
                    Json call = Json::object();
                    if (const auto* id = block.find("id"); id && id->is_string()) call.set("id", *id);
                    call.set("type", Json("function")); call.set("function", std::move(function));
                    calls.push(std::move(call));
                } else if (kind == "tool_result") {
                    std::string result;
                    if (const auto* c = block.find("content")) {
                        if (c->is_string()) result = c->as_string();
                        else if (c->is_array()) for (const auto& part : c->as_array()) {
                            if (auto inner = media_text(part)) result += *inner;
                            else if (const auto* t = part.find("text"); t && t->is_string()) result += t->as_string();
                        }
                    }
                    const auto* is_error = block.find("is_error");
                    if (is_error && is_error->is_bool() && is_error->as_bool()) result = "Error: " + result;
                    if (!text.empty()) { Json m = Json::object(); m.set("role", *role); m.set("content", Json(text)); messages.push(std::move(m)); text.clear(); }
                    Json m = Json::object(); m.set("role", Json("tool")); m.set("content", Json(result));
                    if (const auto* id = block.find("tool_use_id"); id && id->is_string()) m.set("tool_call_id", *id);
                    if (is_error && is_error->is_bool()) m.set("is_error", *is_error);
                    messages.push(std::move(m));
                } else if (kind == "redacted_thinking") {
                } else throw ApiError(400, "invalid_request_error", "unsupported content block type " + kind, "messages");
            }
            if (!text.empty() || calls.size() || !reasoning.empty() || role->as_string() == "assistant") {
                Json m = Json::object(); m.set("role", *role); m.set("content", Json(text));
                if (!reasoning.empty()) m.set("reasoning_content", Json(reasoning));
                if (calls.size()) m.set("tool_calls", std::move(calls));
                messages.push(std::move(m));
            }
        }
        Json chat = Json::object();
        chat.set("messages", std::move(messages));
        const auto* choice = body.find("tool_choice");
        const auto* choice_type = choice && choice->is_object() ? choice->find("type") : nullptr;
        if (choice_type && choice_type->is_string() && choice_type->as_string() == "none") chat.set("tool_choice", Json("none"));
        if (const auto* v = body.find("output_config"); v && !v->is_null()) {  // null members are absent
            if (!v->is_object()) throw ApiError(400, "invalid_request_error", "output_config must be an object", "output_config");
            for (const auto& [key, value] : v->as_object()) {
                if (value.is_null()) continue;
                if (key == "effort" && (config.numeric_reasoning_effort || config.thinking_loop_guard)) chat.set("reasoning_effort", value);
                else throw ApiError(400, "invalid_request_error", "output_config." + key + " is not supported by this server yet", "output_config." + key);
            }
        }
        if (const auto* tools = body.find("tools"); tools && tools->is_array() && tools->size()) {
            Json converted = Json::array();
            for (const auto& tool : tools->as_array()) {
                Json function = Json::object();
                if (const auto* n = tool.find("name")) function.set("name", *n);
                if (const auto* d = tool.find("description")) function.set("description", *d);
                if (const auto* s = tool.find("input_schema")) function.set("parameters", *s);
                Json t = Json::object(); t.set("type", Json("function")); t.set("function", std::move(function));
                converted.push(std::move(t));
            }
            chat.set("tools", std::move(converted));
        }
        thinking = config.default_thinking || chat.find("reasoning_effort");
        if (const auto* t = body.find("thinking"); t && t->is_object())
            if (const auto* type = t->find("type"); type && type->is_string()) {
                const auto& kind = type->as_string();
                if (kind != "enabled" && kind != "disabled" && kind != "adaptive")
                    throw ApiError(400, "invalid_request_error", "thinking.type must be enabled, disabled, or adaptive", "thinking.type");
                thinking = kind != "disabled";
            }
        if (!config.explicit_thinking_only || body.find("thinking")) chat.set("enable_thinking", Json(thinking));
        return chat;
    }

    void messages_count_tokens(HttpResponseWriter& response, const Json& request_body) {
        ApiMediaGuard media_guard;
        const Json& body = media_in(request_body, media::Api::messages);
        bool thinking = false;
        auto chat = anthropic_to_chat(body, thinking);
        if (config.prepare_chat) {
            if (const auto* max = body.find("max_tokens")) chat.set("max_tokens", *max);
            for (const auto& key : config.chat_extension_fields) if (const auto* value = body.find(key)) chat.set(key, *value);
        }
        const auto prompt = chat_prompt(chat);
        Json out = Json::object();
        out.set("input_tokens", Json(static_cast<std::uint64_t>(prompt.tokens.size())));
        response.send(200, "application/json", out.dump());
    }

    void messages(const HttpRequest&, HttpResponseWriter& response, const Json& request_body) {
        ApiMediaGuard media_guard;
        const Json& body = media_in(request_body, media::Api::messages);
        require_one_candidate(body);
        refuse_unexecuted(body, false, false);
        bool thinking = false;
        auto chat = anthropic_to_chat(body, thinking);
        if (config.prepare_chat) {
            if (const auto* max=body.find("max_tokens")) chat.set("max_tokens",*max);
            for (const auto& key:config.chat_extension_fields) if (const auto* value=body.find(key)) chat.set(key,*value);
        }
        const auto prompt = chat_prompt(chat);
        std::string note;
        const auto sampling_params = sampling(body, note);
        if (const auto* t = body.find("thinking"); thinking && t && t->is_object() && t->find("budget_tokens")) {
            const bool guarded = config.thinking_loop_guard && prompt.thinking;
            if (!guarded && sampling_params.requested_sample && !(config.enforce_anthropic_thinking_budget && sampled_thinking_budget()))
                throw ApiError(400, "invalid_request_error", "positive temperature with thinking.budget_tokens requires enforced sampled_thinking_budget (see /v1/capabilities)", "thinking.budget_tokens");
            if (config.engine_thinking_budget && config.enforce_anthropic_thinking_budget) {
                Json options = Json::object(); options.set("thinking_policy", Json("thinking-budget-v1"));
                options.set("max_thinking_tokens", *t->find("budget_tokens")); chat.set("strix", std::move(options));
            } else if (!guarded) note += std::string(note.empty() ? "" : "; ") + "thinking.budget_tokens not enforced: thinking ends by itself or at max_tokens"
                + (config.engine_thinking_budget ? " (the server enforces it with --http-anthropic-thinking-budget enforce)" : "");
        }
        const auto stops = stop_strings(body.find("stop_sequences"));
        const bool stream = bool_or(body, "stream", false);
        const auto interval = keepalive_seconds(body);
        const auto progress_interval = progress_seconds(body);
        const auto* max = body.find("max_tokens");
        if (!max || !max->is_number()) throw ApiError(400, "invalid_request_error", "max_tokens is required", "max_tokens");
        const auto limit = max_tokens(body, prompt.tokens.size());
        const auto spec = constraint(chat, prompt, sampling_params, stops, limit);
        const auto initial_receipt = config.stream_receipts || spec ? receipt(nullptr, note, body, limit, sampling_params, spec) : Json();
        auto ticket = submit(prompt.tokens, limit, sampling_params, body, prompt.stable_prefix, spec, prompt.context,
                             std::move(prompt.message_starts), prompt.session_anchor, prompt.thinking);
        queue_headers(response, *ticket);
        const auto id = config.timed_completion_envelope ? completion_id("msg_") : random_id("msg_");
        RecentRequest entry{id, "messages", "ok", unix_now()};
        const auto stop_reason = [&](const Outcome& o, bool tools) {
            if (!o.matched.empty()) return std::string("stop_sequence");
            if (tools) return std::string("tool_use");
            return o.finish == "length" ? std::string("max_tokens") : std::string("end_turn");
        };
        const auto usage = [&](const Outcome& o) {
            Json u = Json::object();
            const auto reused = o.stats.cached_tokens + o.stats.imported_tokens;  // prefix cache + imported state
            u.set("input_tokens", Json(o.stats.prompt_tokens - std::min(o.stats.prompt_tokens, reused)));
            u.set("cache_read_input_tokens", Json(reused));
            u.set("cache_creation_input_tokens", Json(0));
            u.set("output_tokens", Json(o.output_tokens));
            return u;
        };
        if (!stream) {
            auto outcome = drive(ticket, stops, {}, [&] { return !response.client_gone(); }, {}, spec);
            if (!outcome.error.empty()) {
                ApiError error(outcome.stats.error_status ? outcome.stats.error_status : 500, "api_error", outcome.error, "", outcome.stats.error_code);
                if (spec && outcome.stats.constraint) {
                    error.strix = Json::object(); selection_json(error.strix, *spec, *outcome.stats.constraint, sampling_params.temperature > 0.0);
                }
                throw error;
            }
            const auto parsed = parsed_output(outcome, prompt);
            Json content = Json::array();
            if ((prompt.thinking || outcome.family || config.timed_completion_envelope) && !parsed.reasoning.empty()) {
                Json b = Json::object(); b.set("type", Json("thinking")); b.set("thinking", Json(sanitize_utf8(parsed.reasoning))); b.set("signature", Json(""));
                content.push(std::move(b));
            }
            if (!parsed.content.empty()) {
                Json b = Json::object(); b.set("type", Json("text")); b.set("text", Json(sanitize_utf8(parsed.content)));
                content.push(std::move(b));
            }
            for (const auto& call : parsed.tool_calls.as_array()) {
                Json b = Json::object(); b.set("type", Json("tool_use")); b.set("id", Json(random_id("toolu_")));
                b.set("name", *call.find("name")); b.set("input", *call.find("arguments"));
                content.push(std::move(b));
            }
            Json out = Json::object();
            out.set("id", Json(id)); out.set("type", Json("message")); out.set("role", Json("assistant"));
            out.set("model", Json(config.model_id)); out.set("content", std::move(content));
            out.set("stop_reason", Json(stop_reason(outcome, parsed.tool_calls.size() > 0U)));
            out.set("stop_sequence", outcome.matched.empty() ? Json() : Json(outcome.matched));
            out.set("usage", usage(outcome));
            out.set("strix", (config.stream_receipts ? receipt(&outcome, note, body, limit, sampling_params) : engine_json(outcome, note, body)));
            if (config.timed_completion_envelope) out.set("timings", timing_data(note, &outcome));
            finish_entry(entry, outcome);
            response.send(200, "application/json", out.dump());
            return;
        }
        stream_admission(ticket, body, response, "api_error");
        if (!response.begin_stream(200, "text/event-stream", config.timed_completion_envelope ? Headers{{"Cache-Control","no-cache"}} : Headers{})) { ticket->cancel(); return; }
        StreamWriter writer{response, interval, progress_interval};
        const auto event = [&](const char* name, const Json& data) {
            return writer.write(std::string("event: ") + name + "\ndata: " + data.dump() + "\n\n");
        };
        bool stream_started = false;
        const auto start_stream = [&] {
            if (stream_started) return true;
            stream_started = true;
            Json message = Json::object();
            message.set("id", Json(id)); message.set("type", Json("message")); message.set("role", Json("assistant"));
            message.set("model", Json(config.model_id)); message.set("content", Json::array());
            message.set("stop_reason", Json()); message.set("stop_sequence", Json());
            Json u = Json::object();
            u.set("input_tokens", Json(static_cast<std::uint64_t>(prompt.tokens.size())));
            u.set("cache_read_input_tokens", Json(0));
            u.set("cache_creation_input_tokens", Json(0));
            u.set("output_tokens", Json(0));
            message.set("usage", std::move(u));
            if (config.stream_receipts || spec) message.set("strix", initial_receipt);
            Json start = Json::object(); start.set("type", Json("message_start")); start.set("message", std::move(message));
            return event("message_start", start);
        };
        std::int64_t index = -1;
        std::string open_kind;
        const auto close_block = [&] {
            if (open_kind.empty()) return;
            Json stop = Json::object(); stop.set("type", Json("content_block_stop")); stop.set("index", Json(index));
            event("content_block_stop", stop);
            open_kind.clear();
        };
        const auto open_block = [&](const std::string& kind, Json block) {
            close_block();
            ++index;
            open_kind = kind;
            Json start = Json::object(); start.set("type", Json("content_block_start")); start.set("index", Json(index));
            start.set("content_block", std::move(block));
            event("content_block_start", start);
        };
        start_stream();  // the first event right after the headers, as before; keepalive comments follow it
        ChatSplitter splitter(prompt.thinking, config.reasoning_end_marker, withheld_marker(prompt));
        const auto send_deltas = [&](const std::vector<ChatSplitter::Delta>& deltas) {
            if (!start_stream()) return false;
            for (const auto& d : deltas) {
                if (d.tool_calls.size()) continue;
                const std::string kind = d.reasoning ? "thinking" : "text";
                if (open_kind != kind) {
                    Json block = Json::object(); block.set("type", Json(kind));
                    if (d.reasoning) { block.set("thinking", Json("")); block.set("signature", Json("")); } else block.set("text", Json(""));
                    open_block(kind, std::move(block));
                }
                Json delta = Json::object();
                delta.set("type", Json(d.reasoning ? "thinking_delta" : "text_delta"));
                delta.set(d.reasoning ? "thinking" : "text", Json(sanitize_utf8(d.text)));
                Json e = Json::object(); e.set("type", Json("content_block_delta")); e.set("index", Json(index)); e.set("delta", std::move(delta));
                if (!event("content_block_delta", e)) return false;
            }
            return true;
        };
        auto outcome = drive(ticket, stops, [&](const std::string& text) { return send_deltas(splitter.push(text)); },
            [&] { return !response.client_gone(); }, [&] { return writer.idle(*ticket); }, spec, send_deltas);
        if (!outcome.error.empty()) {  // every request, named session or not: an error event, no message_stop
            auto error = stream_error(outcome, true);
            if (config.stream_receipts || spec) error.set("strix", receipt(&outcome, note, body, limit, sampling_params, spec));
            writer.write("event: error\ndata: " + error.dump() + "\n\n");
            response.end_stream();
            finish_entry(entry, outcome);
            return;
        }
        if (!outcome.family && (!spec || (!spec->program && !spec->thinking))) send_deltas(splitter.finish());
        if (prompt.tools_off && outcome.error.empty()) if (const auto held = parsed_output(outcome, prompt).withheld; !held.empty()) send_deltas({{false, held}});
        bool tools = false;
        if (splitter.saw_tools() || (outcome.family && outcome.family->parsed.tool_calls.size())) {
            const auto parsed = parsed_output(outcome, prompt);
            for (const auto& call : parsed.tool_calls.as_array()) {
                tools = true;
                Json block = Json::object(); block.set("type", Json("tool_use")); block.set("id", Json(random_id("toolu_")));
                block.set("name", *call.find("name")); block.set("input", Json::object());
                open_block("tool_use", std::move(block));
                Json delta = Json::object(); delta.set("type", Json("input_json_delta")); delta.set("partial_json", Json(call.find("arguments")->dump()));
                Json e = Json::object(); e.set("type", Json("content_block_delta")); e.set("index", Json(index)); e.set("delta", std::move(delta));
                event("content_block_delta", e);
            }
        }
        close_block();
        Json delta = Json::object();
        delta.set("stop_reason", Json(stop_reason(outcome, tools)));
        delta.set("stop_sequence", outcome.matched.empty() ? Json() : Json(outcome.matched));
        Json m = Json::object(); m.set("type", Json("message_delta")); m.set("delta", std::move(delta)); m.set("usage", usage(outcome));
        event("message_delta", m);
        Json stop = Json::object(); stop.set("type", Json("message_stop"));
        if (config.stream_receipts || spec) stop.set("strix", receipt(&outcome, note, body, limit, sampling_params, spec));
        else if (!note.empty()) { Json s = Json::object(); s.set("note", Json(note)); stop.set("strix", std::move(s)); }  // a note is never dropped
        if (config.timed_completion_envelope) completion_data(stop,outcome,body,note);
        else if (outcome.repetition && !config.stream_receipts && !spec)
            add_guard_receipt(stop, *outcome.repetition);
        event("message_stop", stop);
        response.end_stream();
        finish_entry(entry, outcome);
    }

    void finish_entry(RecentRequest& entry, const Outcome& o) {
        entry.status = !o.error.empty() ? "error" : o.finish == "cancelled" ? "cancelled" : "done";
        entry.stop_reason = o.finish;
        entry.prompt = o.stats.prompt_tokens; entry.cached = o.stats.cached_tokens; entry.output = o.output_tokens;
        entry.cycles = o.stats.cycles; entry.accepted = o.stats.accepted; entry.proposed = o.stats.proposed;
        entry.queue_ms = o.stats.queue_ms; entry.prefill_ms = o.stats.prefill_ms; entry.decode_ms = o.stats.decode_ms;
        entry.imported = o.stats.imported_tokens;  // every record (its prefill rate); reported as a field only when observed
        entry.first_token_ms = o.stats.first_token_ms;
        entry.ttft_ms = o.stats.first_token_ms ? o.stats.first_token_ms : o.measured_first_token_ms;
        if (o.observed) entry.armed = true;
        entry.power = o.power;  // the receipt drive() built: the same text the response carried
        record(entry);
    }

    // ---- service endpoints ----
    // An arming request: arms (a new period when the last one expired); the period lasts this service's expiry more.
    void arm() {
        if (observe_arm(expiry_seconds)) { const std::lock_guard lock(mutex); armed_unix = unix_now(); }
    }
    // with_power: the request carries the API key (or none is configured); host power telemetry is left out otherwise.
    Json status(bool with_power = true) {
        const auto q = queue.snapshot();
        const bool armed = observe_armed();
        const auto ob = armed ? queue.observed() : ObserveSnapshot{};
        const auto lat = queue.latency();
        Json out = Json::object();
        out.set("schema", Json("strix-serve-status-v1"));
        out.set("thinking_tokens", Json(loop_metrics->thinking.load()));
        out.set("answer_tokens", Json(loop_metrics->answer.load()));
        out.set("uniq4", Json(static_cast<double>(loop_metrics->uniq4.load())));
        out.set("loop_interventions", Json(loop_metrics->interventions.load()));
        if (config.capabilities) out.set("capabilities_id", Json(capabilities_id));
        out.set("model", Json(config.model_id));
        out.set("engine", Json(config.engine_description));
        if (!config.profile_name.empty()) out.set("profile", Json(config.profile_name));
        if (!config.reference_class.empty()) out.set("reference_class", Json(config.reference_class));
        out.set("context_tokens", Json(context_tokens));
        out.set("uptime_seconds", Json(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()));
        std::uint64_t sc = 0, sp = 0, sa = 0;
        {
            std::lock_guard lock(mutex);
            out.set("state", Json(q.running ? std::string("generating") : q.queued ? std::string("queued") : state));
            Json queue_json = Json::object();
            queue_json.set("queued", Json(q.queued)); queue_json.set("running", Json(q.running));
            queue_json.set("completed", Json(q.completed)); queue_json.set("failed", Json(q.failed)); queue_json.set("cancelled", Json(q.cancelled));
            out.set("queue", std::move(queue_json));
            Json totals = Json::object();
            totals.set("requests", Json(requests_total)); totals.set("prompt_tokens", Json(q.prompt_tokens));
            totals.set("cached_tokens", Json(q.cached_tokens)); totals.set("generated_tokens", Json(q.generated_tokens));
            totals.set("busy_seconds", Json(q.busy_seconds));
            out.set("totals", std::move(totals));
            Json list = Json::array();
            for (const auto& r : recent) {
                Json e = Json::object();
                e.set("id", Json(r.id)); e.set("route", Json(r.route)); e.set("time", Json(r.time)); e.set("status", Json(r.status));
                e.set("stop_reason", Json(r.stop_reason));
                e.set("prompt_tokens", Json(r.prompt)); e.set("reused_tokens", Json(r.cached)); e.set("output_tokens", Json(r.output));
                e.set("queue_ms", Json(r.queue_ms)); e.set("prefill_ms", Json(r.prefill_ms)); e.set("decode_ms", Json(r.decode_ms));
                e.set("duration_ms", Json(r.queue_ms + r.prefill_ms + r.decode_ms));
                // the rate of the rows this engine computed: prompt - cached - imported (imported rows were not prefilled here)
                e.set("prefill_tok_s", Json(r.prefill_ms > 0 ? 1000.0 * static_cast<double>(r.prompt - std::min(r.prompt, r.cached + r.imported)) / r.prefill_ms : 0.0));
                e.set("decode_tok_s", Json(r.decode_ms > 0 ? 1000.0 * static_cast<double>(r.output) / r.decode_ms : 0.0));
                e.set("mtp_cycles", Json(r.cycles)); e.set("mtp_accepted", Json(r.accepted)); e.set("mtp_proposed", Json(r.proposed));
                if (r.armed) {  // C8 and C1 fields of observed requests (others: absent, never zero)
                    const auto restored = r.cached + r.imported;
                    e.set("cached_tokens", Json(r.cached)); e.set("imported_tokens", Json(r.imported));
                    e.set("computed_tokens", Json(r.output != 0U && r.prompt > restored ? r.prompt - restored : std::uint64_t{0}));
                    e.set("first_token_ms", r.first_token_ms ? Json(*r.first_token_ms) : Json());
                    if (!r.response_id.empty()) e.set("response_id", Json(r.response_id));
                } else {
                    if (r.first_token_ms) e.set("first_token_ms", Json(*r.first_token_ms));
                    if (r.ttft_ms) e.set("ttft_ms", Json(*r.ttft_ms));
                }
                if (with_power && !r.power.empty()) e.set("power", parse_json(r.power));
                list.push(std::move(e));
            }
            out.set("requests", std::move(list));
            {  // always present (no arming): tells an engine restart from a counter reset; fixed at startup, no token path
                Json instance_json = Json::object();
                instance_json.set("id", Json(instance)); instance_json.set("start_time", Json(start_unix));
                out.set("instance", std::move(instance_json));
            }
            {  // lightweight always-on latency histograms (populated from process start without observe_arm)
                Json l = Json::object();
                l.set("requests", Json(lat.requests));
                l.set("ttft_seconds", histogram_json(lat.ttft_seconds, ttft_seconds_bounds));
                l.set("decode_tokens_per_second", histogram_json(lat.decode_tokens_per_second, decode_tok_s_bounds));
                out.set("latency", std::move(l));
            }
            if (armed) {
                out.set("armed", Json(true));
                out.set("armed_since", armed_unix != 0 ? Json(armed_unix) : Json());
                Json o = Json::object();
                o.set("since", Json("armed"));
                o.set("requests", Json(ob.requests)); o.set("prompt_tokens", Json(ob.prompt_tokens));
                o.set("cached_tokens", Json(ob.cached_tokens)); o.set("imported_tokens", Json(ob.imported_tokens));
                o.set("computed_tokens", Json(ob.computed_tokens));
                o.set("ttft_seconds", histogram_json(ob.ttft_seconds, ttft_seconds_bounds));
                o.set("decode_tokens_per_second", histogram_json(ob.decode_tokens_per_second, decode_tok_s_bounds));
                out.set("observed", std::move(o));
            }
            sc = spec_cycles_total;
            sp = spec_proposed_total;
            sa = spec_accepted_total;
        }
        // Release service lock before invoking potentially slow status providers.
        if (config.status_extra) config.status_extra(out);
        if (!out.find("memory") && config.device_memory_provider) {
            if (const auto mem = config.device_memory_provider()) {
                Json m = Json::object();
                m.set("device_total_bytes", Json(mem->device_total_bytes));
                m.set("device_free_bytes", mem->device_free_bytes ? Json(*mem->device_free_bytes) : Json());
                const auto used = mem->device_used_bytes ? *mem->device_used_bytes
                    : (mem->device_total_bytes && mem->device_free_bytes && mem->device_total_bytes >= *mem->device_free_bytes
                        ? mem->device_total_bytes - *mem->device_free_bytes
                        : mem->weights_bytes + mem->kv_state_bytes + mem->workspace_bytes);
                m.set("device_used_bytes", Json(used));
                m.set("weights_bytes", Json(mem->weights_bytes));
                m.set("kv_state_bytes", Json(mem->kv_state_bytes));
                m.set("workspace_bytes", Json(mem->workspace_bytes));
                if (mem->unified_memory) m.set("unified_memory", Json(*mem->unified_memory));
                out.set("memory", std::move(m));
            }
        }
        if (!out.find("speculation")) {
            if (config.speculation_provider) {
                if (const auto spec = config.speculation_provider()) {
                    Json s = Json::object();
                    s.set("enabled", Json(spec->enabled));
                    if (!spec->kind.empty()) s.set("kind", Json(spec->kind));
                    if (!spec->profile.empty()) s.set("profile", Json(spec->profile));
                    s.set("cycles", Json(spec->cycles));
                    s.set("proposed", Json(spec->proposed));
                    s.set("accepted", Json(spec->accepted));
                    s.set("acceptance_rate", Json(spec->proposed ? static_cast<double>(spec->accepted) / static_cast<double>(spec->proposed) : 0.0));
                    out.set("speculation", std::move(s));
                }
            } else if (sp != 0U || sc != 0U) {
                Json s = Json::object();
                s.set("enabled", Json(true));
                s.set("cycles", Json(sc));
                s.set("proposed", Json(sp));
                s.set("accepted", Json(sa));
                s.set("acceptance_rate", Json(sp ? static_cast<double>(sa) / static_cast<double>(sp) : 0.0));
                out.set("speculation", std::move(s));
            }
        }
        if (!out.find("transport")) {
            if (config.transport_provider) {
                if (const auto tr = config.transport_provider(); tr && tr->world > 1U) {
                    Json t = Json::object();
                    t.set("world", Json(static_cast<std::uint64_t>(tr->world)));
                    t.set("rank", Json(static_cast<std::uint64_t>(tr->rank)));
                    if (!tr->mode.empty()) t.set("mode", Json(tr->mode));
                    if (!tr->link.empty()) t.set("link", Json(tr->link));
                    if (tr->peer_responsive) t.set("peer_responsive", Json(*tr->peer_responsive));
                    t.set("exchanges", Json(tr->exchanges));
                    t.set("bytes_sent", Json(tr->bytes_sent));
                    if (tr->mean_exchange_us) t.set("mean_exchange_us", Json(*tr->mean_exchange_us));
                    out.set("transport", std::move(t));
                }
            } else if (const auto* pt = config.pair_transport) {
                Json t = Json::object();
                t.set("world", Json(std::uint64_t{2}));
                t.set("rank", Json(std::uint64_t{0}));
                t.set("peer_responsive", Json(pt->peer_recently_responsive()));
                out.set("transport", std::move(t));
            }
        }
        // Same slot source as the status_data route below: status_slots is capacity metadata without slot headers.
        deployment_status(out, config.deployment, queue, config.status_slots.value_or(config.http_slots));
        append_prefix_cache_status(out);
        return out;
    }
    void append_prefix_cache_status(Json& out) const {
        if (!out.is_object() || out.find("prefix_cache") || !config.prefix_cache_provider) return;
        const auto pc = config.prefix_cache_provider();
        if (!pc) return;
        Json p = Json::object();
        p.set("eviction_epoch", Json(pc->eviction_epoch));
        Json chains = Json::array();
        for (const std::uint64_t h : pc->evicted_chains) {
            if (h != 0U) chains.push(Json(h));
        }
        p.set("evicted_chains", std::move(chains));
        Json digests = Json::array();
        for (const auto& d : pc->evicted_digests) {
            if (!d.empty()) digests.push(Json(d));
        }
        p.set("evicted_digests", std::move(digests));
        if (pc->full_invalidation) p.set("full_invalidation", Json(true));
        out.set("prefix_cache", std::move(p));
    }
    std::string metrics() {
        const auto q = queue.snapshot();
        std::ostringstream m;
        // exact values: integers print as integers, doubles round-trip (the default 6 significant digits rounded every
        // count above 10^6)
        m.precision(std::numeric_limits<double>::max_digits10);
        const auto counter = [&](const char* name, const char* help, auto value, const char* type = "counter") {
            m << "# HELP " << name << ' ' << help << "\n# TYPE " << name << ' ' << type << '\n' << name << ' ' << value << '\n';
        };
        counter("strix_requests_completed_total", "Generations completed.", q.completed);
        counter("strix_requests_failed_total", "Generations that failed.", q.failed);
        counter("strix_requests_cancelled_total", "Generations cancelled (client gone or stop string).", q.cancelled);
        counter("strix_prompt_tokens_total", "Prompt tokens of finished generations.", q.prompt_tokens);
        counter("strix_prompt_tokens_cached_total", "Prompt tokens restored from the prefix state cache.", q.cached_tokens);
        counter("strix_generated_tokens_total", "Generated tokens.", q.generated_tokens);
        counter("strix_engine_busy_seconds_total", "Seconds the engine spent on generations.", q.busy_seconds);
        counter("strix_queue_waiting", "Generations waiting in the queue.", q.queued, "gauge");
        counter("strix_queue_running", "Generations running.", q.running, "gauge");
        {
            const auto lat = queue.latency();
            histogram_text(m, "strix_latency_ttft_seconds", "Always-on engine-observed time from submit to the first published token.",
                lat.ttft_seconds, ttft_seconds_bounds);
            histogram_text(m, "strix_latency_decode_tokens_per_second", "Always-on per-request decode rate: generated tokens / decode time.",
                lat.decode_tokens_per_second, decode_tok_s_bounds);
        }
        if (observe_armed()) {
            const auto ob = queue.observed();
            counter("strix_instrumentation_armed", "1 while the instrumentation is armed (a scrape arms it; it expires after the last one).", 1, "gauge");
            m << "# HELP strix_engine_info Engine instance of this process.\n# TYPE strix_engine_info gauge\nstrix_engine_info{instance=\""
              << instance << "\",model=\"" << label_value(config.model_id) << "\"} 1\n";
            counter("strix_engine_start_time_seconds", "Unix time the engine process started serving.", start_unix, "gauge");
            counter("strix_prompt_tokens_imported_total", "Prompt tokens whose state was imported from another device (since armed).",
                ob.imported_tokens);
            counter("strix_prompt_tokens_computed_total", "Prompt tokens prefilled by this engine: prompt - cached - imported (since armed).",
                ob.computed_tokens);
            histogram_text(m, "strix_ttft_seconds", "Engine-observed time from submit to the first published token (since armed).",
                ob.ttft_seconds, ttft_seconds_bounds);
            histogram_text(m, "strix_decode_tokens_per_second", "Per-request decode rate: generated tokens / decode time (since armed).",
                ob.decode_tokens_per_second, decode_tok_s_bounds);
        }
        if (config.metrics_extra) m << config.metrics_extra();
        return m.str();
    }
};

ApiService::ApiService(ApiConfig config, std::shared_ptr<const BpeTokenizer> tokenizer, GenerationQueue& queue,
    std::uint64_t context_tokens, bool engine_samples)
    : ApiService(std::move(config), ApiTokenizerBinding(tokenizer ? std::make_shared<BpeApiTokenizer>(std::move(tokenizer)) : nullptr), queue, context_tokens, engine_samples) {}
ApiService::ApiService(ApiConfig config, ApiTokenizerBinding tokenizer, GenerationQueue& queue,
    std::uint64_t context_tokens, bool engine_samples)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(tokenizer.value), queue, context_tokens, engine_samples)) {}
ApiService::~ApiService() = default;

std::vector<std::uint32_t> ApiService::chat_prompt(const Json& body) const {
    auto prompt = prepare_chat_prompt(body);
    if (prompt.embeds) throw std::invalid_argument("chat_prompt: the body holds media; use prepare_chat_prompt, which returns the table of its virtual ids");
    return std::move(prompt.tokens);
}
ApiChatPrompt ApiService::prepare_chat_prompt(const Json& body) const {
    ApiMediaGuard media_guard;
    return impl_->chat_prompt(impl_->media_in(body, media::Api::chat_completions));
}
void ApiService::set_state(std::string state) { const std::lock_guard lock(impl_->mutex); impl_->state = std::move(state); }
void ApiService::wait_for_failed_health(std::chrono::milliseconds timeout) {
    std::unique_lock lock(impl_->mutex);
    impl_->failed_health.wait_for(lock, timeout, [&] { return impl_->failed_health_served; });
}

void ApiService::handle(const HttpRequest& request, HttpResponseWriter& raw_response) {
    auto& impl = *impl_;
    ApiRequestScope request_scope(request, raw_response, impl.config);
    // C1: a valid X-Request-Id names this request's ring record and is echoed on its response
    struct CurrentId {
        explicit CurrentId(const std::string& id) : previous(std::move(current_request_id)) {
            current_request_id = valid_request_id(id) ? id : std::string{};
        }
        ~CurrentId() { current_request_id = std::move(previous); }
        std::string previous;
        CurrentId(const CurrentId&) = delete;
        CurrentId& operator=(const CurrentId&) = delete;
    } const current_id(request.header("x-request-id"));
    // the accepted id is echoed in the response head; the body and stream writes go to the connection directly
    if (!current_request_id.empty()) raw_response.add_response_header("X-Request-Id", current_request_id);
    ApiResponse response(raw_response, request_scope);
    const bool anthropic = request.path == "/v1/messages" || request.path == "/v1/messages/count_tokens";
    // Ollama-compatible routes (/api/* except the strix status document); their errors are {"error": message}
    const bool ollama_route = impl.config.ollama_api && ollama::enabled_by_default() && request.path.starts_with("/api/") && request.path != "/api/status";
    const auto error_body = [&](const ApiError& e) {
        if (ollama_route) return ollama::error_body(e.what());
        Json detail = Json::object();
        if (anthropic) {
            detail.set("type", Json(e.type())); detail.set("message", Json(std::string(e.what())));
            Json out = Json::object(); out.set("type", Json("error")); out.set("error", std::move(detail));
            return out.dump();
        }
        detail.set("message", Json(std::string(e.what()))); detail.set("type", Json(e.type()));
        if (!impl.config.compact_chat_envelope) { detail.set("param", e.param().empty() ? Json() : Json(e.param())); detail.set("code", e.code().empty() ? Json() : Json(e.code())); }
        if (impl.config.timed_completion_envelope && !e.param().empty() &&
            std::string(e.what()) != e.param()+" must be a boolean") detail.set("param", Json(e.param()));
        if (!e.keyword().empty()) detail.set("keyword", Json(e.keyword()));
        Json out = Json::object(); out.set("error", std::move(detail));
        if (!e.strix.is_null()) out.set("strix", e.strix);
        return out.dump();
    };
    try {
        const bool is_get = request.method == "GET" || request.method == "HEAD";
        if (is_get && (request.path == "/" || request.path == "/dashboard")) {
            response.send(200, "text/html; charset=utf-8", dashboard_html(), {{"Cache-Control", "no-store"}});
            return;
        }
        if (is_get && request.path == "/dashboard/bench.js") {
            response.send(200, "application/javascript; charset=utf-8", dashboard_bench_js(), {{"Cache-Control", "no-store"}});
            return;
        }
        if (is_get && (request.path == "/health" || request.path == "/v1/health")) {
            std::string state;
            { const std::lock_guard lock(impl.mutex); state = impl.state; }
            if (impl.queue.draining() && state != "failed") state = "draining";
            BackendHealth pair_evidence;
            if (const auto* pair_transport = impl.config.pair_transport) {
                pair_evidence.pair_failure = pair_transport->pair_failure();
                if (pair_evidence.pair_failure) state = "failed";
                pair_evidence.required_ranks = 2U;
                pair_evidence.responsive_ranks = state == "ready" && pair_transport->peer_recently_responsive() ? 2U : 0U;
                if (pair_evidence.responsive_ranks == 2U) pair_evidence.proof = BackendProof::control_only;
            }
            const auto send_health = [&](int status, const Json& body) {
                response.send(status, "application/json", body.dump());
                if (state == "failed") {
                    const std::lock_guard lock(impl.mutex);
                    impl.failed_health_served = true;
                    impl.failed_health.notify_all();
                }
            };
            if (impl.config.health_record && serve_health_record_enabled()) {
                auto evidence = pair_evidence;
                try {
                    if (impl.config.health_record->backend_probe_enabled && impl.config.health_provider)
                        evidence = impl.config.health_provider();
                } catch (...) { evidence.state = BackendState::failed; }
                if (pair_evidence.required_ranks) {
                    evidence.required_ranks = pair_evidence.required_ranks;
                    evidence.responsive_ranks = pair_evidence.responsive_ranks;
                    evidence.pair_failure = pair_evidence.pair_failure;
                    // A pair control response proves reachability only.
                    if (evidence.proof == BackendProof::none) evidence.proof = pair_evidence.proof;
                }
                auto health = render_health(*impl.config.health_record, evidence, state,
                    impl.config.model_id, impl.queue.snapshot(),
                    impl.config.capabilities ? std::string_view(impl.capabilities_id) : std::string_view{});
                deployment_health(health.body, impl.config.deployment);
                send_health(health.status, health.body);
                return;
            }
            const bool failed = state == "failed", draining = state == "draining";
            Json out = Json::object(); out.set("status", Json(failed ? "failed" : draining ? "draining" : "ok")); if (!impl.config.minimal_metadata) out.set("model", Json(impl.config.model_id));
            if (impl.config.capabilities && !impl.config.minimal_metadata) out.set("capabilities_id", Json(impl.capabilities_id));
            if (pair_evidence.required_ranks) {
                auto backend = Json::object();
                render_pair_health(backend, pair_evidence);
                out.set("backend", std::move(backend));
            }
            deployment_health(out, impl.config.deployment);
            send_health(failed || draining ? 503 : 200, out);
            return;
        }
        if (is_get && request.path == "/metrics") { impl.arm(); response.send(200, "text/plain; version=0.0.4", (impl.config.metrics_data ? impl.config.metrics_data(impl.queue.snapshot()) : impl.metrics())); return; }
        if (is_get && (request.path == "/api/status" || request.path == "/status")) {
            const bool detail = detail_requested(request.query, bool(impl.config.status_data));
            if (detail) impl.arm();
            // Host power telemetry (the process view below and the receipt of each recent request) is not part of the
            // open status: with an API key configured it needs the key. Everything else is served as before.
            bool keyed = true;
            try { impl.authorize(request); } catch (const ApiError&) { keyed = false; }
            auto data = impl.config.status_data ? impl.config.status_data(impl.queue.snapshot(), impl.queue.stopping(), detail) : impl.status(keyed);
            if (impl.config.status_data) {
                deployment_status(data, impl.config.deployment, impl.queue, impl.config.status_slots.value_or(impl.config.http_slots));
                impl.append_prefix_cache_status(data);
            }
            // STRIX_SERVE_RECEIPT=1: the engine's cycle ledger (tools/serve_bench.py finds it by its schema value).
            if (cycle_receipt_enabled() && data.is_object() && cycle_ledger().totals().cycles) data.set("cycle_ledger", parse_json(cycle_ledger().json()));
            // Shared power view (sources, latest stored reading, totals since start); absent with STRIX_POWER_SAMPLER=0.
            if (keyed && data.is_object() && power::sampler_enabled()) data.set("power", parse_json(power::status_json()));
            // Shared route receipt (process totals, levers, explicitly set switches): same view, same access rule as power.
            if (keyed && data.is_object() && ::strix::route::enabled()) data.set("route", parse_json(::strix::route::json()));
            // STRIX_MOE_ROUTE_STATS=1: the MoE route tap's receipt so far (union per visit and image, bytes), same access rule.
            if (keyed && data.is_object())
                if (const auto moe_route = ::strix::moe::route_stats_status(); !moe_route.empty())
                    data.set("moe_route", parse_json(moe_route));
            response.send(200, "application/json", data.dump());
            return;
        }
        impl.authorize(request);
        if (refuse_unexpected_worker(request, response, impl.config.deployment)) return;
        if (refuse_unavailable_ownership(request, response, impl.config.deployment, request_scope.cluster_lease)) return;
        if (ollama_route) { impl.ollama_api(request, response); return; }
        if (handle_deployment_route(request, response, impl.queue, impl.config.deployment, impl.config.on_drain)) return;
        if (is_get && request.path == "/v1/cache/stats" && impl.config.state_cache_stats) {
            response.send(200,"application/json",impl.config.state_cache_stats()); return;
        }
        if (impl.config.route_data) {
            const auto data = family_call([&] { return impl.config.route_data(request); });
            if (data) { response.send(200,"application/json",data->dump()); return; }
        }
        if (impl.config.engine_routes && family_call([&] { return impl.config.engine_routes(request, response); }, true)) return;
        if (is_get && request.path == "/v1/capabilities" && impl.config.capabilities) {
            response.send(200, "application/json", impl.capabilities_document.dump());
            return;
        }
        if (is_get && request.path == "/v1/effective-config") {
            Json env_obj = Json::object();
            Json levers_obj = Json::object();
            Json effective_obj = Json::object();
            const auto published_levers = ::strix::levers::published();
            for (const auto& entry : published_levers.entries) {
                Json row = Json::object();
                row.set("value", Json(entry.value));
                row.set("source", Json(::strix::levers::source_name(entry.source)));
                levers_obj.set(entry.name, std::move(row));
                effective_obj.set(entry.name, Json(entry.value));
            }
            for (const auto& entry : ::strix::envcfg::registered()) {
                Json row = Json::object();
                row.set("value", Json(entry.value));
                row.set("set", Json(entry.set));
                env_obj.set(entry.name, std::move(row));
                effective_obj.set(entry.name, Json(entry.value));
            }
            Json out = Json::object();
            out.set("object", Json("strix.effective_config"));
            out.set("version", Json(1));
            out.set("env", std::move(env_obj));
            out.set("levers", std::move(levers_obj));
            out.set("effective", std::move(effective_obj));
            response.send(200, "application/json", out.dump());
            return;
        }
        const auto model_object = [&] {
            Json model = Json::object();
            model.set("id", Json(impl.config.model_id)); model.set("object", Json("model")); if (!impl.config.minimal_metadata) model.set("created", Json(impl.start_unix));
            if (impl.config.capabilities && !impl.config.minimal_metadata) model.set("capabilities_id", Json(impl.capabilities_id));
            if (!impl.config.minimal_metadata) model.set("owned_by", Json("strix"));
            model.set("context_length", Json(impl.context_tokens));
            if (!impl.media_kinds.empty()) {
                Json adapters = Json::object();
                for (const auto& entry : impl.media_kinds) adapters.set(entry.kind, Json(entry.adapter->identity()));
                model.set("media_adapters", std::move(adapters));
            }
            return model;
        };
        if (is_get && request.path == "/v1/models") {
            Json data = Json::array(); data.push(model_object());
            Json out = Json::object(); out.set("object", Json("list")); out.set("data", std::move(data));
            response.send(200, "application/json", out.dump());
            return;
        }
        if (is_get && request.path.starts_with("/v1/models/") && request.path.size() > std::string_view("/v1/models/").size()) {
            const auto id = std::string_view(request.path).substr(std::string_view("/v1/models/").size());
            if (id != impl.config.model_id)
                throw ApiError(404, "not_found_error", "model not found: " + std::string(id));
            response.send(200, "application/json", model_object().dump());
            return;
        }
        const auto known_get_route = [&](std::string_view p) {
            return p == "/" || p == "/dashboard" || p == "/dashboard/bench.js" || p == "/health" || p == "/v1/health" ||
                p == "/metrics" || p == "/api/status" || p == "/status" || p == "/v1/models" ||
                p == "/v1/effective-config" ||
                (p.starts_with("/v1/models/") && p.size() > std::string_view("/v1/models/").size()) ||
                (p == "/v1/capabilities" && impl.config.capabilities) ||
                (p == "/v1/cache/stats" && impl.config.state_cache_stats);
        };
        const bool h3_route = request.path == h3::http::images || request.path == h3::http::videos;
        const auto known_post_route = [&](std::string_view p) {
            return p == h3::http::images || p == h3::http::videos ||
                p == "/v1/chat/completions" || p == "/v1/completions" || p == "/v1/messages" ||
                p == "/v1/messages/count_tokens" ||
                (p == "/v1/responses" && impl.config.responses) || p == "/tokenize" || p == "/detokenize";
        };
        if (request.method != "POST") {
            if (known_get_route(request.path)) {
                raw_response.add_response_header("Allow", "GET, HEAD");
                throw ApiError(405, "invalid_request_error", "method not allowed: " + request.method + " " + request.path);
            }
            if (known_post_route(request.path)) {
                raw_response.add_response_header("Allow", "POST");
                throw ApiError(405, "invalid_request_error", "method not allowed: " + request.method + " " + request.path);
            }
            throw ApiError(404, impl.config.timed_completion_envelope ? "server_error" : "not_found_error",
                std::string(impl.config.timed_completion_envelope ? "no route " : "unknown route ") + request.method + " " + request.path);
        }
        if (known_get_route(request.path)) {
            raw_response.add_response_header("Allow", "GET, HEAD");
            throw ApiError(405, "invalid_request_error", "method not allowed: " + request.method + " " + request.path);
        }
        if (request.path == "/v1/responses" && !impl.config.responses)
            throw ApiError(404, "not_found_error", "unknown route " + request.path);
        Json body;
        try { body = (h3_route || impl.config.strict_request_json) ? parse_json_unique(request.body) : parse_request_json(request.body); }
        catch (const JsonError& e) { throw ApiError(400, "invalid_request_error", (impl.config.timed_completion_envelope ? std::string() : std::string("invalid JSON body: ")) + e.what()); }
        if (!body.is_object()) {
            if (impl.config.timed_completion_envelope) {
                if (request.path=="/v1/chat/completions") throw ApiError(400,"invalid_request_error","messages required");
                if (request.path=="/v1/completions") throw ApiError(400,"invalid_request_error","prompt (string) required");
                if (request.path=="/tokenize") throw ApiError(400,"invalid_request_error","text required");
            }
            throw ApiError(400, "invalid_request_error", "the request body must be a JSON object");
        }
        if (h3_route) {
            try {
                const auto result = impl.config.media_worker.dispatch(request.path, body);
                response.send(200, "application/json", result.dump());
                return;
            } catch (const h3::http::Error& e) {
                const char* type = e.status == 501 ? "not_implemented_error" :
                                   e.status >= 500 ? "server_error" : "invalid_request_error";
                throw ApiError(e.status, type, e.what(), e.param, e.code);
            }
        }
        const bool token_route = request.path=="/v1/chat/completions" || request.path=="/v1/completions" ||
            request.path=="/v1/messages" || request.path=="/v1/messages/count_tokens" || request.path=="/v1/responses" ||
            request.path=="/tokenize" || request.path=="/detokenize";
        if (token_route && request.path.starts_with("/v1/")) {
            try { refuse_moe_overrides(body); }
            catch (const RequestFieldError& e) { throw ApiError(400, "invalid_request_error", e.what(), e.param); }
        }
        if (!impl.tokenizer && token_route) throw ApiError(503,"server_error","tokenizer is unavailable");
        if (token_route && impl.config.validate_request) family_call([&] { impl.config.validate_request(request, body); });
        if (request.path == "/v1/chat/completions") impl.chat_completions(response, body, true);
        else if (request.path == "/v1/completions") impl.completions(request, response, body);
        else if (request.path == "/v1/responses" && impl.config.responses) impl.responses(request, response, body);
        else if (request.path == "/v1/messages") impl.messages(request, response, body);
        else if (request.path == "/v1/messages/count_tokens") impl.messages_count_tokens(response, body);
        else if (request.path == "/tokenize") {
            std::vector<std::uint32_t> ids;
            ApiMediaGuard media_guard;
            if (const auto* messages = body.find("messages")) {
                static_cast<void>(messages);
                ids = impl.chat_prompt(impl.media_in(body, media::Api::chat_completions)).tokens;
                if (media_guard.state.table) ids = media_guard.state.real; // real ids only; the rows are listed below
            }
            else if (const auto* text = body.find(impl.config.tokenize_text_field ? "text" : "prompt"); text && text->is_string()) ids = impl.tokenizer->encode(text->as_string(), true);
            else throw ApiError(400, "invalid_request_error", impl.config.tokenize_text_field ? "text required" : "tokenize takes a prompt string or chat messages");
            Json tokens = Json::array();
            for (const auto id : ids) tokens.push(Json(static_cast<std::uint64_t>(id)));
            Json out = Json::object(); out.set("tokens", std::move(tokens)); if (!impl.config.tokenize_text_field) out.set("count", Json(static_cast<std::uint64_t>(ids.size())));
            if (media_guard.state.table) {
                Json images = Json::array(), other = Json::array();
                for (const auto& entry : media_guard.state.listing.as_array())
                    (entry.find("type")->as_string() == "image" ? images : other).push(entry);
                out.set("images", std::move(images));
                if (other.size() > 0U) out.set("media", std::move(other));
            }
            response.send(200, "application/json", out.dump());
        } else if (request.path == "/detokenize") {
            const auto* tokens = body.find("tokens");
            if (!tokens || !tokens->is_array()) throw ApiError(400, "invalid_request_error", "detokenize takes a tokens array");
            std::vector<std::uint32_t> ids;
            for (const auto& id : tokens->as_array()) {
                if (!id.is_number() || id.as_int() < 0 || static_cast<std::uint64_t>(id.as_int()) >= family_call([&] { return impl.tokenizer->vocab_size(); }))
                    throw ApiError(400, "invalid_request_error", "token IDs must be in the vocabulary");
                ids.push_back(static_cast<std::uint32_t>(id.as_int()));
            }
            Json out = Json::object(); out.set("text", Json(sanitize_utf8(impl.tokenizer->decode(ids))));
            response.send(200, "application/json", out.dump());
        } else throw ApiError(404, impl.config.timed_completion_envelope ? "server_error" : "not_found_error",
            std::string(impl.config.timed_completion_envelope ? "no route " : "unknown route ") + request.path);
    } catch (const ollama::RequestError& e) {
        if (response.stream_started()) throw;
        if (e.status() >= 500 && e.status() != 501) impl.record(RecentRequest{"", request.path, "error", unix_now()});
        response.send(e.status(), "application/json", ollama::error_body(e.what()));
    } catch (const SessionApiError& e) {
        if (response.stream_started()) throw;
        response.send(e.status,"application/json",session_error(e.code,e.what()).dump());
    } catch (const ApiError& e) {
        if (response.stream_started()) throw;
        RecentRequest entry{"", request.path, "error", unix_now()};
        if (e.status() >= 500) {
            impl.record(entry);
            std::fprintf(stderr, "strix-http-error/v1 status=%d path=%s error=%s\n", e.status(), request.path.c_str(),
                         e.what());
        }
        if (!e.retry_after().empty()) response.add_response_header("Retry-After", e.retry_after());
        response.send(e.status(), "application/json", error_body(e));
    } catch (const std::exception& e) {
        if (response.stream_started()) throw;
        impl.record(RecentRequest{"", request.path, "error", unix_now()});
        std::fprintf(stderr, "strix-http-error/v1 status=500 path=%s error=%s\n", request.path.c_str(), e.what());
        response.send(500, "application/json", error_body(ApiError(500, anthropic ? "api_error" : "server_error", e.what())));
    }
}

}  // namespace strix::serve
