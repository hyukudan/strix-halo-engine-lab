#include "strix/serve/replica_proxy.hpp"

#include "strix/serve/dashboard_html.hpp"
#include "strix/serve/dashboard_bench_js.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/serve/http_client.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace strix::serve {
namespace {

// Headers that describe one connection, not the message: never copied across the proxy.
bool hop_by_hop(std::string_view name) {
    static constexpr std::array<std::string_view, 10> names{"host", "connection", "content-length",
        "transfer-encoding", "keep-alive", "proxy-connection", "te", "upgrade", "expect", "trailer"};
    for (const auto n : names) if (n == name) return true;
    return false;
}

std::string error_body(std::string_view type, std::string_view message) {
    Json detail = Json::object();
    detail.set("type", Json(type));
    detail.set("message", Json(message));
    Json out = Json::object();
    out.set("error", std::move(detail));
    return out.dump();
}

// Decode the URI spelling once, before the socket host is used for either resolution or dialing.
std::optional<std::string> decode_uri_zone(std::string_view zone) {
    if (zone.empty()) return std::nullopt;
    constexpr std::string_view unreserved =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
    std::string out;
    for (std::size_t i = 0; i < zone.size(); ++i) {
        if (zone[i] != '%') {
            if (unreserved.find(zone[i]) == std::string_view::npos) return std::nullopt;
            out += zone[i];
            continue;
        }
        if (zone.size() - i < 3) return std::nullopt;
        unsigned value = 0;
        const auto* first = zone.data() + i + 1;
        const auto parsed = std::from_chars(first, first + 2, value, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != first + 2 || value <= 32 || value == 127)
            return std::nullopt;
        const auto ch = static_cast<char>(value);
        if (std::string_view("/:[]").find(ch) != std::string_view::npos) return std::nullopt;
        out += ch;
        i += 2;
    }
    return out;
}

std::string replica_label(const ReplicaEndpoint& replica) {
    return "--replica " + replica.host + ":" + std::to_string(replica.port);
}

} // namespace

std::optional<ReplicaEndpoint> parse_replica_endpoint(std::string_view text) {
    constexpr std::string_view scheme = "http://";
    const bool uri = text.starts_with(scheme);
    if (uri) text.remove_prefix(scheme.size());
    while (!text.empty() && text.back() == '/') text.remove_suffix(1);
    const auto colon = text.rfind(':');
    if (colon == std::string_view::npos || colon == 0 || colon + 1 == text.size()) return std::nullopt;
    const auto digits = text.substr(colon + 1);
    unsigned port = 0;
    const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), port);
    if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() || port == 0 || port > 65535)
        return std::nullopt;
    auto host = text.substr(0, colon);
    if (host.find_first_of("/ \t\r\n") != std::string_view::npos || host.find('\0') != std::string_view::npos)
        return std::nullopt;
    const bool bracketed = host.size() > 2 && host.front() == '[' && host.back() == ']';
    if (bracketed) host = host.substr(1, host.size() - 2);
    if (host.find_first_of("[]") != std::string_view::npos) return std::nullopt;
    if (const auto zone = host.find('%'); uri && zone != std::string_view::npos) {
        if (!bracketed || host.find(':') >= zone || !host.substr(zone).starts_with("%25")) return std::nullopt;
        const auto decoded = decode_uri_zone(host.substr(zone + 3));
        if (!decoded) return std::nullopt;
        return ReplicaEndpoint{std::string(host.substr(0, zone + 1)) + *decoded, static_cast<std::uint16_t>(port)};
    }
    return ReplicaEndpoint{std::string(host), static_cast<std::uint16_t>(port)};
}

namespace {

std::vector<std::vector<std::string>> distinct_replica_hosts(const std::vector<ReplicaEndpoint>& replicas) {
    std::set<std::pair<std::string, std::uint16_t>> seen;
    std::vector<std::vector<std::string>> resolved;
    for (const auto& replica : replicas) {
        auto hosts = resolve_http_hosts(replica.host, replica.port);
        if (hosts.empty()) throw std::invalid_argument(replica_label(replica) + " cannot be resolved");
        for (const auto& host : hosts)
            if (!seen.emplace(host, replica.port).second)
                throw std::invalid_argument(replica_label(replica) +
                    " resolves to a repeated socket address; each replica must be a distinct worker");
        resolved.push_back(std::move(hosts));
    }
    return resolved;
}

} // namespace

void require_distinct_replicas(const std::vector<ReplicaEndpoint>& replicas) {
    (void)distinct_replica_hosts(replicas);
}

namespace {

ReplicaRouterOptions router_options(const ReplicaProxyConfig& config) {
    ReplicaRouterOptions options;
    options.affinity_entries = config.affinity_entries;
    options.block_bytes = config.block_bytes;
    options.work = config.work;
    options.prefer_capacity = config.pair;
    options.idle_peer_guard = config.idle_peer_guard;
    options.slot_cap = config.slot_cap;
    options.session_escape_when_full = config.session_escape_when_full;
    options.guard_min_prefix_tokens = config.guard_min_prefix_tokens;
    options.guard_cost_ratio = config.guard_cost_ratio;
    options.cohort_dilation = config.cohort_dilation;
    options.estimator_warmup_samples = config.estimator_warmup_samples;
    options.estimator_stale_placements = config.estimator_stale_placements;
    options.allow_heterogeneous = config.allow_heterogeneous;
    options.cluster = config.cluster;
    return options;
}

// The id of `DELETE /v1/sessions/<id>`, else empty.
std::string_view session_delete_id(const HttpRequest& request) {
    constexpr std::string_view sessions = "/v1/sessions/";
    const std::string_view path = request.path;
    if (request.method != "DELETE" || !path.starts_with(sessions)) return {};
    const auto id = path.substr(sessions.size());
    return id.find('/') == std::string_view::npos ? id : std::string_view{};
}

// A session command (`POST /v1/sessions/<id>/checkpoint|park|resume`): its success shows where the session lives.
bool session_command_route(const HttpRequest& request) {
    constexpr std::string_view sessions = "/v1/sessions/";
    const std::string_view path = request.path;
    if (request.method != "POST" || !path.starts_with(sessions)) return false;
    const auto tail = path.substr(sessions.size());
    const auto slash = tail.find('/');
    if (slash == std::string_view::npos || slash == 0U) return false;
    const auto op = tail.substr(slash + 1U);
    return op == "checkpoint" || op == "park" || op == "resume";
}

// True for the payload of an unnamed SSE event that carries generated output: a chat or text completion chunk with
// a non-empty `choices[].delta.content` / `reasoning_content` / `reasoning` / `tool_calls` or `choices[].text`.
// The chunk a worker sends before prefill ends (role only, empty text, receipt only), the terminal chunk (finish
// reason, usage) and `[DONE]` are not output.
bool completion_chunk_has_output(std::string_view data) {
    if (data.find("\"choices\"") == std::string_view::npos) return false;
    Json chunk;
    try { chunk = parse_json(data); } catch (const std::exception&) { return false; }
    if (!chunk.is_object()) return false;
    const Json* choices = chunk.find("choices");
    if (!choices || !choices->is_array()) return false;
    const auto text = [](const Json& object, const char* key) {
        const Json* value = object.find(key);
        return value && value->is_string() && !value->as_string().empty();
    };
    for (const auto& choice : choices->as_array()) {
        if (!choice.is_object()) continue;
        if (text(choice, "text")) return true;
        const Json* delta = choice.find("delta");
        if (!delta || !delta->is_object()) continue;
        if (text(*delta, "content") || text(*delta, "reasoning_content") || text(*delta, "reasoning")) return true;
        const Json* calls = delta->find("tool_calls");
        if (calls && calls->is_array() && !calls->as_array().empty()) return true;
    }
    return false;
}

// Token events of an SSE body delivered in arbitrary pieces. A token event is an event that carries generated
// output: an event named `*.delta` or `content_block_delta` (the Responses and Messages streams), or an unnamed
// event whose data is a completion chunk with output (above). Not token events: comment frames (`: progress {...}`,
// `: keepalive`), which a worker writes during prefill; the events it sends right after the headers
// (`response.created`, `response.in_progress`, `message_start`, an empty first chunk); block and item framing;
// `[DONE]`. A frame larger than kMaxFrameBytes is passed through like every other byte and not classified.
class SseTokenEvents {
public:
    static constexpr std::size_t kMaxFrameBytes = std::size_t{1} << 20U;
    // Feeds one piece of the body; returns the token events it completed.
    std::uint64_t feed(std::string_view piece) {
        std::uint64_t completed = 0;
        for (const char c : piece) {
            if (c != '\n') {
                if (line_.size() < kMaxFrameBytes) line_ += c; else oversized_ = true;
                continue;
            }
            if (!line_.empty() && line_.back() == '\r') line_.pop_back();
            if (line_.empty()) completed += dispatch() ? 1U : 0U;
            else field(line_);
            line_.clear();
        }
        tokens_ += completed;
        return completed;
    }
    [[nodiscard]] std::uint64_t tokens() const noexcept { return tokens_; }

private:
    void field(std::string_view line) {
        if (line.front() == ':') return;   // comment
        const auto colon = line.find(':');
        const auto name = line.substr(0, colon);
        auto value = colon == std::string_view::npos ? std::string_view{} : line.substr(colon + 1U);
        if (value.starts_with(' ')) value.remove_prefix(1);
        if (name == "event") event_.assign(value);
        else if (name == "data") {
            if (data_.size() + value.size() + 1U > kMaxFrameBytes) { oversized_ = true; return; }
            if (has_data_) data_ += '\n';
            data_ += value;
            has_data_ = true;
        }
    }
    // End of one frame. A frame without a data field (comments only, a bare event name) is not an event.
    bool dispatch() {
        const bool classified = has_data_ && !oversized_;
        bool token = false;
        if (classified && data_ != "[DONE]")
            token = event_.empty() ? completion_chunk_has_output(data_)
                                   : std::string_view(event_).ends_with(".delta") || event_ == "content_block_delta";
        event_.clear();
        data_.clear();
        has_data_ = oversized_ = false;
        return token;
    }

    std::string line_, event_, data_;
    bool has_data_ = false, oversized_ = false;
    std::uint64_t tokens_ = 0;
};

// Represent active ring-leased replicas as temporarily saturated (healthy = true, slots_busy >= slots_total)
// instead of passing them in ReplicaRouter's dead/failed `excluded` bitmask. Keeping candidate == true avoids
// poisoning cluster group health (`broken_group_mask`) after early peer release and preserves pinned session
// bindings (which wait in AdmissionQueue with RouteReason::saturated instead of re-binding to a peer).
std::vector<ReplicaState> apply_ring_lease_capacity(const std::vector<ReplicaState>& states,
                                                    std::uint64_t ring_leased_mask) {
    std::vector<ReplicaState> effective = states;
    if (ring_leased_mask == 0U) return effective;
    for (std::size_t r = 0; r < effective.size() && r < 64U; ++r) {
        if (((ring_leased_mask >> r) & 1U) == 0U) continue;
        auto& s = effective[r];
        s.capacity.slots_busy = std::max<std::uint64_t>(s.capacity.slots_total, 1U);
        s.capacity.shadow_slots = 0U;
        s.routed_at_probe.reset();
    }
    return effective;
}

} // namespace

ReplicaProxy::ReplicaProxy(ReplicaProxyConfig config)
    : config_(std::move(config)), router_(config_.replicas.size(), router_options(config_)),
      states_(config_.replicas.size()), generations_(config_.replicas.size()), counters_(config_.replicas.size()),
      queue_(config_.queue_aging_tokens_per_ms) {}

void ReplicaProxy::capacity_changed() {
    queue_.wake();
}

void ReplicaProxy::sync_prefix_evictions(std::size_t replica, const ReplicaState& prev, const ReplicaState& next) {
    if (!prev.healthy || !next.healthy) return;
    if (next.prefix_eviction_epoch == prev.prefix_eviction_epoch) return;
    if (next.prefix_eviction_epoch < prev.prefix_eviction_epoch ||
        (next.prefix_eviction_epoch - prev.prefix_eviction_epoch) > 1U ||
        next.prefix_full_invalidation ||
        (next.evicted_prefix_chains.empty() && next.evicted_prefix_prompts.empty())) {
        router_.forget_all_prefixes(replica);
    } else {
        for (const std::uint64_t h : next.evicted_prefix_chains) router_.forget_prefix(h, replica);
        for (const auto& p : next.evicted_prefix_prompts) router_.forget_prefix(p, replica);
    }
    ++counters_[replica].prefix_evictions_synced;
}

ReplicaState ReplicaProxy::probe(std::size_t replica, const std::string& connect_host) const {
    HttpClientRequest request;
    request.host = config_.replicas[replica].host;
    request.port = config_.replicas[replica].port;
    request.connect_host = connect_host;
    request.target = config_.status_target;
    request.connect_timeout_ms = config_.connect_timeout_ms;
    request.idle_timeout_ms = config_.status_timeout_ms;
    std::string body;
    const auto result = http_fetch(request, body);
    if (result.ok && result.head.status == 200) {
        if (auto parsed = replica_state_from_status(body, config_.cluster.has_value())) {
            // Legacy status writers publish the context only through the model list. A missing model list is
            // harmless: placement falls back to the published KV pool size.
            if (parsed->healthy && parsed->context_tokens == 0U &&
                (parsed->kv_bytes_per_token != 0U || config_.kv_bytes_per_token != 0U)) {
                request.target = "/v1/models";
                const auto models_result = http_fetch(request, body);
                if (models_result.ok && models_result.head.status == 200) try {
                    const auto models = parse_json(body);
                    if (const auto* data = models.find("data"); data && data->is_array())
                        for (const auto& model : data->as_array())
                            if (const auto* context = model.find("context_length"); context && context->is_number()) {
                                const double n = context->as_double();
                                if (n >= 1.0 && n <= static_cast<double>(UINT32_MAX)) {
                                    const auto limit = static_cast<std::uint64_t>(n);
                                    parsed->context_tokens = parsed->context_tokens ? std::min(parsed->context_tokens, limit) : limit;
                                }
                            }
                } catch (const std::exception&) { /* Optional metadata; the KV pool remains the fallback. */ }
            }
            return std::move(*parsed);
        }
    }
    return {};
}

void ReplicaProxy::admit_distinct_workers() {
    const auto resolved = distinct_replica_hosts(config_.replicas);
    std::set<std::string> instances;
    std::vector<std::string> connect_hosts;
    std::vector<ReplicaState> states;
    for (std::size_t r = 0; r < resolved.size(); ++r) {
        for (const auto& host : resolved[r]) {
            auto state = probe(r, host);
            if (state.worker_instance_id.empty()) continue;
            if (!instances.insert(state.worker_instance_id).second)
                throw std::invalid_argument(replica_label(config_.replicas[r]) + " worker instance is already configured");
            connect_hosts.push_back(host);
            states.push_back(std::move(state));
            break;
        }
        if (states.size() != r + 1)
            throw std::invalid_argument(replica_label(config_.replicas[r]) + " did not report worker_instance_id");
    }
    std::string execution;
    std::string model;
    if (config_.allow_heterogeneous) {
        const bool published_model = std::any_of(states.begin(), states.end(),
            [](const ReplicaState& state) { return !state.model_id.empty(); });
        if (published_model || config_.cluster) {
            for (std::size_t r = 0; r < states.size(); ++r) {
                if (states[r].model_id.empty())
                    throw std::invalid_argument(replica_label(config_.replicas[r]) + " did not report model");
                if (states[r].model_id != states.front().model_id)
                    throw std::invalid_argument(replica_label(config_.replicas[r]) +
                        " serves a different model than " + replica_label(config_.replicas.front()) +
                        " (model differs)");
            }
            model = states.front().model_id;
        }
        if (config_.cluster) {
            for (std::size_t r = 0; r < states.size(); ++r) {
                if (states[r].execution_identity.empty())
                    throw std::invalid_argument(replica_label(config_.replicas[r]) + " did not report execution_identity");
            }
            for (std::size_t r = 0; r < states.size(); ++r) {
                if (states[r].cluster.group.empty()) continue;
                for (std::size_t j = r + 1; j < states.size(); ++j) {
                    if (states[j].cluster.group != states[r].cluster.group) continue;
                    if (states[j].execution_identity != states[r].execution_identity)
                        throw std::invalid_argument(replica_label(config_.replicas[j]) +
                            " executes a different pack, tier, numerical profile or lever set than " +
                            replica_label(config_.replicas[r]) + " in cluster group '" + states[r].cluster.group +
                            "' (execution_identity differs)");
                }
            }
        }
    } else {
        // One execution per placement: a request must return the same tokens whichever worker serves it. A pair launch
        // requires the identity; otherwise it is required as soon as one worker publishes it.
        const bool published = std::any_of(states.begin(), states.end(),
            [](const ReplicaState& state) { return !state.execution_identity.empty(); });
        if (published || config_.pair || config_.cluster) {
            for (std::size_t r = 0; r < states.size(); ++r) {
                if (states[r].execution_identity.empty())
                    throw std::invalid_argument(replica_label(config_.replicas[r]) + " did not report execution_identity");
                if (states[r].execution_identity != states.front().execution_identity)
                    throw std::invalid_argument(replica_label(config_.replicas[r]) +
                        " executes a different pack, tier, numerical profile or lever set than " +
                        replica_label(config_.replicas.front()) + " (execution_identity differs)");
            }
            execution = states.front().execution_identity;
        }
    }
    std::vector<AdmittedGroupRole> roles;
    bool has_group = false;
    if (config_.cluster) {
        if (!config_.allow_heterogeneous && execution != config_.cluster->execution_identity)
            throw std::invalid_argument("adaptive cluster: calibration does not match worker execution_identity");
        if (!cluster_members_compatible(*config_.cluster, states))
            throw std::invalid_argument("adaptive cluster: incompatible worker group, ranks or tier");
        roles.resize(states.size());
        for (std::size_t r = 0; r < states.size(); ++r) {
            roles[r].group = states[r].cluster.group;
            roles[r].rank = states[r].cluster.rank;
            if (!roles[r].group.empty()) {
                roles[r].execution_identity = states[r].execution_identity;
                has_group = true;
            }
        }
    }
    ++status_sweep_;
    admitted_execution_ = std::move(execution);
    admitted_model_ = std::move(model);
    admitted_roles_ = std::move(roles);
    has_admitted_group_ = has_group;
    connect_hosts_ = std::move(connect_hosts);
    states_ = std::move(states);
}

void ReplicaProxy::refresh() {
    const bool pinned = !connect_hosts_.empty();
    if (config_.cluster && !pinned) {
        admit_distinct_workers();
        return;
    }
    if (!pinned) {
        for (std::size_t r = 0; r < config_.replicas.size(); ++r) {
            const auto routed_before = router_.inflight(r);
            const auto reserved_before = router_.reserved_kv(r);
            auto next = probe(r, {});
            next.routed_at_probe = std::max(routed_before, router_.inflight(r));
            next.reserved_kv_at_probe = std::min(reserved_before, router_.reserved_kv(r));
            const std::lock_guard lock(mutex_);
            const bool replaced = states_[r].worker_instance_id != next.worker_instance_id;
            if ((states_[r].healthy && !next.healthy) || replaced) router_.forget(r);
            else sync_prefix_evictions(r, states_[r], next);
            if (states_[r].healthy != next.healthy || replaced)
                ++generations_[r];
            next.ewma_ms_per_token = router_.ewma_ms_per_token(r);
            next.ewma_prefill_ms_per_ktok = router_.ewma_prefill_ms_per_ktok(r);
            states_[r] = std::move(next);
            if (r + 1U == config_.replicas.size()) ++status_sweep_;
            // Published and announced under one lock: no arrival places on the new state before the queue's turn.
            capacity_changed();
        }
        return;
    }

    std::vector<ReplicaState> next;
    for (std::size_t r = 0; r < connect_hosts_.size(); ++r) {
        const auto routed_before = router_.inflight(r);
        const auto reserved_before = router_.reserved_kv(r);
        next.push_back(probe(r, connect_hosts_[r]));
        next.back().routed_at_probe = std::max(routed_before, router_.inflight(r));
        next.back().reserved_kv_at_probe = std::min(reserved_before, router_.reserved_kv(r));
    }

    // Publish one sweep together so a changed identity cannot temporarily add a duplicate load slot.
    const std::lock_guard lock(mutex_);
    ++status_sweep_;
    for (std::size_t r = 0; r < next.size(); ++r) {
        auto& state = next[r];
        const auto& id = state.worker_instance_id;
        if (id.empty() || std::count_if(next.begin(), next.end(), [&](const ReplicaState& peer) {
                return peer.worker_instance_id == id;
            }) > 1)
            state.healthy = false;
        // A replaced worker is routable only with the admitted execution (same pack, tier, numerics, levers),
        // or with the admitted model in opt-in heterogeneous mode.
        if (!admitted_execution_.empty() && state.execution_identity != admitted_execution_) state.healthy = false;
        if (!admitted_model_.empty() && state.model_id != admitted_model_) state.healthy = false;
        if (config_.cluster && config_.allow_heterogeneous && state.execution_identity.empty()) state.healthy = false;
    }
    if (config_.cluster) {
        if (admitted_roles_.size() != next.size()) {
            for (auto& worker : next) worker.healthy = false;
        } else {
            // Standalone workers must remain standalone (cannot silently join a group on refresh).
            for (std::size_t r = 0; r < next.size(); ++r) {
                if (admitted_roles_[r].group.empty() && !next[r].cluster.group.empty()) {
                    next[r].healthy = false;
                    next[r].cluster = {};
                }
            }
            // Validate each admitted cluster group independently: exact (group, rank, tier, execution_identity)
            // immutability and health for every member (including followers 1..K-1), without letting an unhealthy
            // standalone worker mark a healthy TP group unhealthy.
            std::vector<bool> checked_group(next.size(), false);
            for (std::size_t r = 0; r < next.size(); ++r) {
                if (checked_group[r] || admitted_roles_[r].group.empty()) continue;
                const auto& group = admitted_roles_[r].group;
                std::vector<std::size_t> members;
                bool group_ok = true;
                for (std::size_t j = r; j < next.size(); ++j) {
                    if (admitted_roles_[j].group != group) continue;
                    checked_group[j] = true;
                    members.push_back(j);
                    const auto& w = next[j];
                    if (!w.healthy || w.cluster.group != admitted_roles_[j].group ||
                        w.cluster.rank != admitted_roles_[j].rank || w.cluster.tier != config_.cluster->tier ||
                        w.execution_identity != admitted_roles_[j].execution_identity) {
                        group_ok = false;
                    }
                }
                if (!group_ok) {
                    for (const std::size_t m : members) {
                        next[m].healthy = false;
                        next[m].cluster = {};
                    }
                }
            }
            if (!cluster_members_compatible(*config_.cluster, next)) {
                for (auto& worker : next) worker.healthy = false;
            }
        }
    }
    for (std::size_t r = 0; r < next.size(); ++r) {
        auto& state = next[r];
        const auto& id = state.worker_instance_id;
        const bool replaced = states_[r].worker_instance_id != id;
        if ((states_[r].healthy && !state.healthy) || replaced) router_.forget(r);
        else sync_prefix_evictions(r, states_[r], state);
        if (states_[r].healthy != state.healthy || replaced) ++generations_[r];
        state.ewma_ms_per_token = router_.ewma_ms_per_token(r);
        state.ewma_prefill_ms_per_ktok = router_.ewma_prefill_ms_per_ktok(r);
    }
    states_ = std::move(next);
    capacity_changed();
}

std::uint64_t ReplicaProxy::kv_bytes_per_token() const {
    if (config_.kv_bytes_per_token != 0U) return config_.kv_bytes_per_token;
    if (!config_.kv_from_workers) return 0;  // a published value reserves nothing until the deployment opts in
    // Workers of one admitted execution publish one layout; the largest value is the safe credit otherwise.
    std::uint64_t published = 0;
    for (const auto& state : states_) {
        if (!state.healthy) continue;
        // A worker without a published layout or free KV would never be chosen once a credit is reserved.
        if (config_.kv_require_every_worker && (state.kv_bytes_per_token == 0U || !state.capacity.kv_bytes_free))
            return 0;
        published = std::max(published, state.kv_bytes_per_token);
    }
    return published;
}

std::vector<ReplicaState> ReplicaProxy::states() const {
    const std::lock_guard lock(mutex_);
    return states_;
}

Json ReplicaProxy::status() const {
    const std::lock_guard lock(mutex_);
    Json replicas = Json::array();
    for (std::size_t r = 0; r < states_.size(); ++r) {
        const auto& s = states_[r];
        Json capacity = Json::object();
        capacity.set("slots_total", Json(s.capacity.slots_total));
        capacity.set("slots_busy", Json(s.capacity.slots_busy));
        capacity.set("kv_bytes_free", s.capacity.kv_bytes_free ? Json(*s.capacity.kv_bytes_free) : Json());
        capacity.set("queue_depth", Json(s.capacity.queue_depth));
        Json row = Json::object();
        row.set("index", Json(static_cast<std::uint64_t>(r)));
        row.set("endpoint", Json(config_.replicas[r].host + ":" + std::to_string(config_.replicas[r].port)));
        row.set("healthy", Json(s.healthy));
        if (!s.execution_identity.empty()) row.set("execution_identity", Json(s.execution_identity));
        if (!admitted_execution_.empty() && s.execution_identity != admitted_execution_)
            row.set("refusal", Json("execution_identity differs from the admitted workers"));
        else if (r < admitted_roles_.size() && !admitted_roles_[r].execution_identity.empty() &&
                 s.execution_identity != admitted_roles_[r].execution_identity)
            row.set("refusal", Json("execution_identity differs from the admitted cluster group"));
        else if (!admitted_model_.empty() && s.model_id != admitted_model_)
            row.set("refusal", Json("model differs from the admitted workers"));
        row.set("capacity", std::move(capacity));
        if (config_.cluster) {
            row.set("phase_prompt_rows", s.phase_prompt_rows);
            if (!s.cluster.group.empty()) row.set("cluster", cluster_worker_json(s.cluster));
            if (!s.cluster_status.is_null()) row.set("cluster_status", s.cluster_status);
        }
        row.set("inflight", Json(router_.inflight(r)));
        row.set("decode_slots_inflight", Json(router_.decode_slots_inflight(r)));
        row.set("prefill_tokens_inflight", Json(router_.prefill_tokens_inflight(r)));
        row.set("ewma_ms_per_token", Json(router_.ewma_ms_per_token(r)));
        row.set("ewma_prefill_ms_per_ktok", Json(router_.ewma_prefill_ms_per_ktok(r)));
        row.set("forwarded", Json(counters_[r].forwarded));
        row.set("failed", Json(counters_[r].failed));
        row.set("refused_at_dispatch", Json(counters_[r].refused));
        row.set("unverified_at_dispatch", Json(counters_[r].unverified));
        row.set("by_session", Json(counters_[r].by_session));
        row.set("by_prefix", Json(counters_[r].by_prefix));
        row.set("by_load", Json(counters_[r].by_load));
        row.set("by_fanout", Json(counters_[r].by_fanout));
        row.set("prefix_eviction_epoch", Json(s.prefix_eviction_epoch));
        row.set("prefix_evictions_synced", Json(counters_[r].prefix_evictions_synced));
        replicas.as_array().push_back(std::move(row));
    }
    Json out = Json::object();
    out.set("replicas", std::move(replicas));
    out.set("status_sweep", status_sweep_);
    if (config_.cluster) {
        auto stats = router_.cluster_counters().json();
        auto admitted = Json::object();
        for (std::size_t i = 0; i < acknowledged_.size(); ++i)
            admitted.set(std::string(cluster_mode_name(static_cast<ClusterExecutionMode>(i))), acknowledged_[i]);
        stats.set("acknowledged", std::move(admitted));
        stats.set("ownership_declines", ownership_declines_);
        stats.set("policy", cluster_policy_json(*config_.cluster));
        out.set("adaptive_cluster", std::move(stats));
    }
    if (config_.pair) out.set("pair_decode", Json("replica"));
    out.set("allow_heterogeneous", Json(config_.allow_heterogeneous));
    if (!admitted_execution_.empty()) out.set("execution_identity", Json(admitted_execution_));
    if (!admitted_model_.empty()) out.set("model", Json(admitted_model_));
    out.set("retried_before_send", Json(retried_.load()));
    if (config_.work != WorkPolicy::count) out.set("work_aware", Json(true));
    out.set("work_policy", Json(std::string(work_policy_name(config_.work))));
    if (const auto kv = kv_bytes_per_token()) {
        out.set("kv_bytes_per_token", Json(kv));
        out.set("kv_bytes_per_token_source", Json(config_.kv_bytes_per_token ? "config" : "worker"));
    }
    out.set("kv_reservation", Json(config_.kv_bytes_per_token ? "config" : !config_.kv_from_workers ? "off"
        : config_.kv_require_every_worker ? "worker-if-every-worker-publishes" : "worker"));
    out.set("policy_preset", Json(config_.policy_preset));
    out.set("idle_peer_guard", Json(config_.idle_peer_guard));
    out.set("slot_cap", Json(config_.slot_cap));
    out.set("session_escape_when_full", Json(config_.session_escape_when_full));
    out.set("cohort_dilation", Json(config_.cohort_dilation));
    // Speeds are measured on SSE generation streams only (token events); other generations give no sample.
    out.set("estimator_source", Json(config_.work == WorkPolicy::priced ? "sse-token-events" : "off"));
    out.set("unmeasured_generations", Json(unmeasured_.load()));
    out.set("queued", Json(static_cast<std::uint64_t>(queue_.queued())));
    out.set("queued_total", Json(queued_total_.load()));
    out.set("queue_timeouts", Json(queue_timeouts_.load()));
    out.set("queue_rejected", Json(queue_rejected_.load()));
    out.set("unplaced", Json(unplaced_.load()));
    return out;
}

std::string ReplicaProxy::metrics() const {
    const auto prom_label = [](std::string_view v) {
        std::string out;
        out.reserve(v.size());
        for (const char c : v) {
            if (c == '\\' || c == '"') { out.push_back('\\'); out.push_back(c); }
            else if (c == '\n') out += "\\n";
            else out.push_back(c);
        }
        return out;
    };
    const std::lock_guard lock(mutex_);
    std::uint64_t healthy = 0;
    for (const auto& s : states_) healthy += s.healthy ? 1U : 0U;
    std::ostringstream m;
    const auto metric = [&](const char* name, const char* help, const char* type, auto value) {
        m << "# HELP " << name << ' ' << help << "\n# TYPE " << name << ' ' << type << '\n' << name << ' ' << value << '\n';
    };
    metric("strix_router_replicas", "Configured replica count.", "gauge", states_.size());
    metric("strix_router_replicas_healthy", "Healthy replica count.", "gauge", healthy);
    metric("strix_router_status_sweeps_total", "Completed replica status refresh sweeps.", "counter", status_sweep_);
    metric("strix_router_queue_waiting", "Requests currently queued waiting for a replica slot.", "gauge",
           static_cast<std::uint64_t>(queue_.queued()));
    metric("strix_router_queued_requests_total", "Total requests that entered the router queue.", "counter", queued_total_.load());
    metric("strix_router_queue_timeouts_total", "Queued requests that timed out waiting for a slot.", "counter",
           queue_timeouts_.load());
    metric("strix_router_queue_rejected_total", "Requests rejected because the router queue was full.", "counter",
           queue_rejected_.load());
    metric("strix_router_unplaced_total", "Requests that could not be placed on any replica.", "counter", unplaced_.load());
    metric("strix_router_retried_before_send_total", "Requests retried on another replica before sending bytes.", "counter",
           retried_.load());
    metric("strix_router_unmeasured_generations_total", "Non-SSE generation requests not timed by the router estimator.", "counter",
           unmeasured_.load());

    const auto per_replica = [&](const char* name, const char* help, const char* type, auto fn) {
        m << "# HELP " << name << ' ' << help << "\n# TYPE " << name << ' ' << type << '\n';
        for (std::size_t r = 0; r < states_.size(); ++r) {
            const std::string ep = prom_label(config_.replicas[r].host + ":" + std::to_string(config_.replicas[r].port));
            m << name << "{replica=\"" << r << "\",endpoint=\"" << ep << "\"} " << fn(r) << '\n';
        }
    };
    per_replica("strix_router_replica_healthy", "1 if replica is healthy, 0 otherwise.", "gauge",
                [&](std::size_t r) { return states_[r].healthy ? 1 : 0; });
    per_replica("strix_router_replica_inflight", "Requests currently in flight to replica.", "gauge",
                [&](std::size_t r) { return router_.inflight(r); });
    per_replica("strix_router_replica_decode_inflight", "Decode slots currently in flight to replica.", "gauge",
                [&](std::size_t r) { return router_.decode_slots_inflight(r); });
    per_replica("strix_router_replica_forwarded_total", "Requests forwarded to replica.", "counter",
                [&](std::size_t r) { return counters_[r].forwarded; });
    per_replica("strix_router_replica_failed_total", "Requests that failed on replica.", "counter",
                [&](std::size_t r) { return counters_[r].failed; });
    per_replica("strix_router_replica_slots_busy", "Busy slots reported by replica.", "gauge",
                [&](std::size_t r) { return states_[r].capacity.slots_busy; });
    per_replica("strix_router_replica_slots", "Total slots reported by replica.", "gauge",
                [&](std::size_t r) { return states_[r].capacity.slots_total; });
    per_replica("strix_router_replica_queue_depth", "Queue depth reported by replica.", "gauge",
                [&](std::size_t r) { return states_[r].capacity.queue_depth; });
    return m.str();
}

void ReplicaProxy::handle(const HttpRequest& request, HttpResponseWriter& response) {
    const bool is_get = request.method == "GET" || request.method == "HEAD";
    if (is_get && (request.path == "/" || request.path == "/dashboard")) {
        response.send(200, "text/html; charset=utf-8", dashboard_html(),
                      {{"Cache-Control", "no-store"},
                       {"X-Frame-Options", "DENY"},
                       {"X-Content-Type-Options", "nosniff"},
                       {"Referrer-Policy", "no-referrer"}});
        return;
    }
    if (request.path == "/dashboard/bench.js") {
        if (!is_get) {
            response.send(405, "application/json",
                          error_body("invalid_request_error", "method not allowed: " + request.method + " " + request.path),
                          {{"Allow", "GET, HEAD"}});
            return;
        }
        response.send(200, "application/javascript; charset=utf-8", dashboard_bench_js(),
                      {{"Cache-Control", "no-store"},
                       {"X-Frame-Options", "DENY"},
                       {"X-Content-Type-Options", "nosniff"},
                       {"Referrer-Policy", "no-referrer"}});
        return;
    }
    if (is_get && request.path == "/metrics") {
        response.send(200, "text/plain; version=0.0.4; charset=utf-8", metrics());
        return;
    }
    if (is_get && (request.path == "/router/status" || request.path == "/status")) {
        response.send(200, "application/json", status().dump());
        return;
    }
    if (is_get && (request.path == "/health" || request.path == "/v1/health")) {
        std::uint64_t healthy = 0;
        for (const auto& s : states()) healthy += s.healthy ? 1U : 0U;
        Json out = Json::object();
        out.set("status", Json(healthy ? "ok" : "unavailable"));
        out.set("replicas_healthy", Json(healthy));
        out.set("replicas_total", Json(static_cast<std::uint64_t>(config_.replicas.size())));
        response.send(healthy ? 200 : 503, "application/json", out.dump());
        return;
    }
    forward(request, response);
}

ReplicaProxy::Placed ReplicaProxy::place(RouteRequest& route, std::uint64_t excluded,
    std::optional<std::uint64_t> turn, AdmissionDrain* drain) {
    // Selection also publishes affinity. Order both with refresh's health and affinity updates.
    const std::lock_guard lock(mutex_);
    Placed placed;
    // Capacity changes are announced to the queue under this lock (capacity_changed()). A waiter whose turn was
    // granted before the last change must not take what that change freed: the queue orders the new turn.
    if (turn && !queue_.current(*turn)) {
        placed.stale = true;
        return placed;
    }
    if (route.holds_slot && ring_leased_mask_ != 0U) {
        const auto effective_states = apply_ring_lease_capacity(states_, ring_leased_mask_);
        const std::uint64_t effective_excluded = config_.slot_cap ? excluded : (excluded | ring_leased_mask_);
        placed.replica = router_.place(route, effective_states, effective_excluded, drain);
        placed.reason = router_.last_reason();
        if (!config_.slot_cap && placed.replica == kNoReplica && placed.reason == RouteReason::none) {
            for (std::uint32_t r = 0; r < states_.size() && r < 64U; ++r) {
                if (states_[r].healthy && ((excluded >> r) & 1U) == 0U &&
                    ((ring_leased_mask_ >> r) & 1U) != 0U) {
                    placed.reason = RouteReason::saturated;
                    break;
                }
            }
        }
    } else {
        placed.replica = router_.place(route, states_, excluded, drain);
        placed.reason = router_.last_reason();
    }
    if (placed.replica != kNoReplica) {
        route.kv_bytes_required = estimated_kv_bytes(route, states_[placed.replica]);
        // The ledger is charged. Keep rollback under the placement lock
        // until the nonthrowing move to the forwarding guard is possible.
        try {
#ifdef STRIX_REPLICA_PROXY_TEST_PAUSE
            STRIX_REPLICA_PROXY_TEST_PAUSE(copy_metadata);
#endif
            placed.generation = generations_[placed.replica];
            placed.expect_worker = states_[placed.replica].worker_instance_id;
            placed.expect_execution = !admitted_execution_.empty()
                ? admitted_execution_
                : (config_.cluster ? states_[placed.replica].execution_identity : std::string{});
            if (config_.cluster && route.holds_slot) {
                placed.mode = router_.cluster_counters().last.mode;
                placed.group = states_[placed.replica].cluster.group;
                if (!placed.group.empty()) {
                    placed.ownership = placed.mode == ClusterExecutionMode::lockstep_pair ? "joint" : "local";
                    std::size_t peer_idx = kNoReplica;
                    for (std::size_t j = 0; j < states_.size(); ++j) {
                        if (j == placed.replica || states_[j].cluster.group != placed.group) continue;
                        if (peer_idx == kNoReplica || states_[j].cluster.rank == 0) peer_idx = j;
                    }
                    if (peer_idx != kNoReplica) placed.peer = states_[peer_idx].worker_instance_id;
                }
            }
        } catch (...) {
            router_.finished(placed.replica, route);
            if (route.holds_slot) capacity_changed();
            throw;
        }
    }
    return placed;
}

HttpClientRequest ReplicaProxy::outgoing(const HttpRequest& request, std::size_t replica,
    const std::string& expect_worker, const std::string& expect_execution) const {
    HttpClientRequest out;
    out.host = config_.replicas[replica].host;
    out.port = config_.replicas[replica].port;
    if (!connect_hosts_.empty()) out.connect_host = connect_hosts_[replica];
    out.method = request.method;
    out.target = request.target.empty() ? request.path : request.target;
    out.body = request.body;
    out.connect_timeout_ms = config_.connect_timeout_ms;
    out.idle_timeout_ms = config_.idle_timeout_ms;
    for (const auto& h : request.headers)
        if (!hop_by_hop(h.first) && h.first != kExpectWorkerHeader && h.first != kExpectExecutionHeader &&
            h.first != kPrefixBlockBytesHeader &&
            h.first != kClusterOwnershipHeader && h.first != kClusterPeerHeader && h.first != kClusterGroupHeader &&
            h.first != kAdmittedOwnershipHeader && h.first != kAdmittedEpochHeader)
            out.headers.push_back(h);
    // Dispatch-time admission: the worker that accepts this connection checks that it is the instance placed
    // here and executes the admitted identity, and refuses (409 + x-strix-refusal) before any work otherwise.
    // This covers a restart or replacement at the same socket between status sweeps.
    if (!expect_worker.empty()) out.headers.emplace_back(std::string(kExpectWorkerHeader), expect_worker);
    if (!expect_execution.empty()) out.headers.emplace_back(std::string(kExpectExecutionHeader), expect_execution);
    if (config_.block_bytes != 0U)
        out.headers.emplace_back(std::string(kPrefixBlockBytesHeader), std::to_string(config_.block_bytes));
    return out;
}

bool ReplicaProxy::quarantine(std::size_t replica, std::uint64_t generation) {
    if (generations_[replica] != generation) return false;
    states_[replica].healthy = false;
    ++generations_[replica];
    router_.forget(replica);
    return true;
}

void ReplicaProxy::delete_session(const HttpRequest& request, HttpResponseWriter& response, std::string_view session) {
    struct Target {
        std::size_t replica;
        std::uint64_t generation;
        std::string expect_worker;
        std::string expect_execution;
    };
    std::vector<Target> targets;
    std::size_t holder = kNoReplica;
    {
        const std::lock_guard lock(mutex_);
        holder = router_.session_replica(session);
        for (std::size_t r = 0; r < states_.size(); ++r) {
            if (!states_[r].healthy) continue;
            const std::string expect_exec = !admitted_execution_.empty()
                ? admitted_execution_
                : (config_.cluster ? states_[r].execution_identity : std::string{});
            targets.push_back({r, generations_[r], states_[r].worker_instance_id, expect_exec});
        }
    }
    if (targets.empty()) {
        ++unplaced_;
        response.send(503, "application/json", error_body("overloaded_error", "no healthy replica"), {{"Retry-After", "1"}});
        return;
    }
    struct Answer {
        std::size_t replica = kNoReplica;
        int status = 0;
        std::string content_type, body;
        std::vector<std::pair<std::string, std::string>> headers;
    };
    std::vector<Answer> answers;
    std::string failure;
    // One replica after the other, to the end: a client that leaves does not stop a delete half way.
    for (const auto& target : targets) {
        const auto out = outgoing(request, target.replica, target.expect_worker, target.expect_execution);
        Answer answer;
        answer.replica = target.replica;
        bool refused = false, unverified = false;
        HttpClientSink sink;
        sink.on_head = [&](const HttpClientHead& head) {
            answer.status = head.status;
            if (head.status == 409 && head.header(kRefusalHeader) == kRefusalWorkerIdentity) {
                refused = true;
                return true;
            }
            if (!target.expect_worker.empty() && head.status >= 200 && head.status < 300 &&
                head.header(kAdmittedWorkerHeader) != target.expect_worker) {
                unverified = true;
                return false;
            }
            answer.content_type = head.header("content-type");
            for (const auto& h : head.headers)
                if (!hop_by_hop(h.first) && h.first != "content-type" && h.first != "x-accel-buffering")
                    answer.headers.push_back(h);
            return true;
        };
        sink.on_data = [&](std::string_view data) {
            if (!refused && !unverified) answer.body.append(data);
            return true;
        };
        const auto result = http_exchange(out, sink);
        const std::lock_guard lock(mutex_);
        auto& counters = counters_[target.replica];
        if (refused || unverified) {
            (void)quarantine(target.replica, target.generation);
            ++(refused ? counters.refused : counters.unverified);
            continue;
        }
        if (!result.ok) {
            (void)quarantine(target.replica, target.generation);
            ++counters.failed;
            if (failure.empty()) failure = "replica " + std::to_string(target.replica) + " failed: " + result.error;
            continue;
        }
        ++counters.forwarded;
        ++counters.by_fanout;
        answers.push_back(std::move(answer));
    }
    const auto success = [](const Answer& a) { return a.status >= 200 && a.status < 300; };
    const auto settled = [&](const Answer& a) { return success(a) || a.status == 404; };
    // The binding goes once the session is gone from its holder (deleted, or not there). A holder that did not
    // answer keeps it, so the session's remaining state stays reachable; a holder that left the rotation lost its
    // bindings already.
    bool holder_pending = false;
    for (const auto& target : targets) holder_pending |= target.replica == holder;
    for (const auto& a : answers) if (a.replica == holder && settled(a)) holder_pending = false;
    if (!holder_pending) router_.release_session(session);
    if (answers.empty()) {
        response.send(502, "application/json", error_body("api_error", failure.empty() ? "no replica answered" : failure));
        return;
    }
    const Answer* relayed = nullptr;
    for (const auto& a : answers) if (success(a) && (!relayed || a.replica == holder)) relayed = &a;
    for (const auto& a : answers) if (!relayed && a.replica == holder) relayed = &a;
    if (!relayed) relayed = &answers.front();
    auto headers = relayed->headers;
    headers.emplace_back("X-Strix-Replica", std::to_string(relayed->replica));
    headers.emplace_back("X-Strix-Fanout", std::to_string(answers.size()));
    response.send(relayed->status, relayed->content_type.empty() ? "application/octet-stream" : relayed->content_type,
        relayed->body, headers);
}

void ReplicaProxy::forward(const HttpRequest& request, HttpResponseWriter& response) {
    RouteKeyStorage storage;
    auto route = route_request_from_http(request.path, request.header("x-session-id"), request.body, storage,
                                          config_.cluster.has_value());
    if (const auto session = session_delete_id(request); !session.empty()) {
        delete_session(request, response, session);
        return;
    }
    const bool generates_tokens = generation_route(request);
    // Only a generation occupies a worker slot: control requests are outside the cap and the admission queue.
    route.holds_slot = generates_tokens;
    // The priced policy reads the SSE framing of generation streams to time token events; nothing else does.
    const bool measured = generates_tokens && config_.work == WorkPolicy::priced;
    std::uint64_t kv_per_token = 0;
    std::size_t max_queued = config_.max_queued;
    AdmissionBatch batch;
    {
        const std::lock_guard lock(mutex_);
        kv_per_token = kv_bytes_per_token();
        if (generates_tokens && config_.cluster && has_admitted_group_ && route.session_key.empty() &&
            !route.media_parts && route.prompt_tokens && route.prompt_tokens < config_.cluster->long_prefill_tokens) {
            batch.estimated_tokens = route.estimated_tokens;
            const auto worker_idle = [&](std::size_t r) {
                const auto& s = states_[r];
                const bool ring_leased = r < 64U && ((ring_leased_mask_ >> r) & 1U) != 0U;
                return s.healthy && !ring_leased && !s.capacity.slots_busy && !s.capacity.queue_depth && !router_.inflight(r);
            };
            bool any_healthy_busy = false;
            for (std::size_t r = 0; r < states_.size(); ++r) {
                if (states_[r].healthy && !worker_idle(r)) { any_healthy_busy = true; break; }
            }
            bool any_group_ready = false;
            if (!any_healthy_busy && admitted_roles_.size() == states_.size()) {
                std::vector<bool> checked(states_.size(), false);
                for (std::size_t r = 0; r < states_.size(); ++r) {
                    if (checked[r] || admitted_roles_[r].group.empty()) continue;
                    const auto& g = admitted_roles_[r].group;
                    bool all_idle = true;
                    for (std::size_t j = r; j < states_.size(); ++j) {
                        if (admitted_roles_[j].group != g) continue;
                        checked[j] = true;
                        all_idle &= worker_idle(j);
                    }
                    if (all_idle) { any_group_ready = true; break; }
                }
            }
            if (any_group_ready) batch.gather = std::chrono::milliseconds(config_.cluster->arrival_gather_ms);
        }
        if (max_queued == ReplicaProxyConfig::kAutoMaxQueued) {
            std::uint64_t slots = 0;
            for (const auto& state : states_)
                if (state.healthy) slots += std::min<std::uint64_t>(state.capacity.slots_total, 1U << 20U);
            max_queued = static_cast<std::size_t>(4U * slots);
        }
    }
    if (generates_tokens) route.kv_bytes_per_token = kv_per_token;
    std::uint64_t excluded = 0;
    for (;;) {
#ifdef STRIX_REPLICA_PROXY_TEST_PAUSE
        STRIX_REPLICA_PROXY_TEST_PAUSE(before_placement);
#endif
        // A retry never starts a new gather. Keep the existing priority
        // queue as the only owner of waiting requests and their deadlines.
        if (route.local_only || excluded) batch = {};
        const bool behind_waiters = config_.slot_cap && route.holds_slot &&
            (queue_.queued() != 0U || (max_queued && batch.gather.count() > 0));
        Placed placed;
        if (behind_waiters) placed.reason = RouteReason::saturated;
        else placed = place(route, excluded);
        const char* refusal = nullptr;
        if (placed.replica == kNoReplica && placed.reason == RouteReason::saturated) {
            const auto waited = queue_.wait(route.prompt_tokens, max_queued,
                std::chrono::milliseconds(std::max(config_.queue_timeout_ms, 0)), [&](std::uint64_t turn, AdmissionDrain& drain) {
                    placed = place(route, excluded, turn, &drain);
                    if (placed.stale) return AdmissionQueue::Try::stale;
                    if (placed.replica != kNoReplica) return AdmissionQueue::Try::placed;
                    return placed.reason == RouteReason::saturated ? AdmissionQueue::Try::saturated
                                                                 : AdmissionQueue::Try::unplaceable;
                }, [&] { return response.client_gone(); }, AdmissionQueue::kCancelPoll, batch);
            if (waited != AdmissionQueue::Result::full) ++queued_total_;   // it entered the queue
            if (waited == AdmissionQueue::Result::cancelled) return;
            if (waited == AdmissionQueue::Result::full) { ++queue_rejected_; refusal = "every replica slot is busy and the admission queue is full"; }
            if (waited == AdmissionQueue::Result::timeout) { ++queue_timeouts_; refusal = "every replica slot stayed busy for the admission timeout"; }
        }
        const std::size_t replica = placed.replica;
        if (replica == kNoReplica) {
            ++unplaced_;
            if (!refusal) refusal = (route.kv_bytes_required || route.kv_bytes_per_token) ? "no replica with sufficient KV capacity" : "no healthy replica";
            response.send(503, "application/json", error_body("overloaded_error", refusal), {{"Retry-After", "1"}});
            return;
        }
        const std::uint64_t generation = placed.generation;
        const RouteReason reason = placed.reason;
        const std::string& expect_worker = placed.expect_worker;
        struct Placement {
            ReplicaProxy& proxy;
            std::size_t replica;
            const RouteRequest& request;
            ReplicaRouter::Completion completion{};
            bool active = true;
            void release() noexcept {
                if (!active) return;
                active = false;
                // The slot is returned and the queue told under the lock that orders placements, so no arrival
                // can place between the two and take the slot ahead of a waiter.
                const std::lock_guard lock(proxy.mutex_);
                proxy.router_.finished(replica, request, completion);
                if (request.holds_slot) proxy.capacity_changed();
            }
            ~Placement() { release(); }
        } placement{*this, replica, route};
        auto out = outgoing(request, replica, expect_worker, placed.expect_execution);
        if (!placed.ownership.empty()) {
            out.headers.emplace_back(std::string(kClusterOwnershipHeader), placed.ownership);
            out.headers.emplace_back(std::string(kClusterPeerHeader), placed.peer);
            out.headers.emplace_back(std::string(kClusterGroupHeader), placed.group);
        }

        // Streams (SSE, or any body without a length) pass through as they arrive; a body with a Content-Length is
        // delivered whole, so the client sees the same bytes and the same framing a replica would send.
        bool started = false, streaming = false, client_lost = false, refused = false, unverified = false;
        bool ownership_declined = false;
        int status = 0;
        std::string content_type, buffered;
        std::vector<std::pair<std::string, std::string>> headers;
        // Phase clock of this attempt: dispatch, first token event (the prompt left prefill), last token event.
        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point from, Clock::time_point to) {
            return std::chrono::duration<double, std::milli>(to - from).count();
        };
        const auto dispatched = Clock::now();
        Clock::time_point first_output{}, last_output{};
        bool event_stream = false;
        SseTokenEvents events;
        HttpClientSink sink;
        sink.cancelled = [&] { return response.client_gone(); };
        sink.on_head = [&](const HttpClientHead& head) {
            status = head.status;
            if (status == 409 && !placed.ownership.empty() && head.header(kRefusalHeader) == kRefusalClusterOwnership &&
                head.header(kAdmittedWorkerHeader) == expect_worker) {
                ownership_declined = true;
                return true;
            }
            // The worker refused the placement before doing any work: never relay it, place the request again.
            if (head.status == 409 && head.header(kRefusalHeader) == kRefusalWorkerIdentity) {
                refused = true;
                return true;
            }
            // Participation: the placed worker names itself on the head once it verified the expectations. A worker
            // that did not (an older build at the same socket ignores the headers) is never relayed: stop reading,
            // which cancels its request, quarantine it and place the request again. Only a success answer carries
            // work (tokens); an error the worker returns before its dispatch check (authentication 401 / 403, a bad
            // request) did no work and is relayed as is, so an admitted worker's auth failure keeps its status and
            // its health.
            if (head.status >= 200 && head.status < 300) {
                if ((!expect_worker.empty() && head.header(kAdmittedWorkerHeader) != expect_worker) ||
                    (!placed.ownership.empty() && head.header(kAdmittedOwnershipHeader) != placed.ownership)) {
                    unverified = true;
                    return false;
                }
                if (placed.mode != ClusterExecutionMode::count) {
                    const std::lock_guard lock(mutex_);
                    if (!placed.ownership.empty()) {
                        const auto value = head.header(kAdmittedEpochHeader);
                        std::uint64_t epoch = 0;
                        const auto end = value.data() + value.size();
                        const auto parsed = std::from_chars(value.data(), end, epoch);
                        if (parsed.ec != std::errc{} || parsed.ptr != end) {
                            unverified = true;
                            return false;
                        }
                        bool peer_match = false;
                        std::size_t leader = kNoReplica;
                        for (std::size_t j = 0; j < states_.size(); ++j) {
                            if (states_[j].cluster.group != placed.group) continue;
                            if (states_[j].cluster.rank == 0) leader = j;
                            if (j != replica && states_[j].worker_instance_id == placed.peer) peer_match = true;
                        }
                        if (generations_[replica] == generation && peer_match && leader != kNoReplica) {
                            router_.confirm_ownership(leader, placed.ownership == "joint", epoch);
                        }
                    }
                    const auto executed_mode = placed.mode == ClusterExecutionMode::asymmetric_dp_with_prefill_offload
                        ? ClusterExecutionMode::replicated_dp
                        : placed.mode;
                    ++acknowledged_[static_cast<std::size_t>(executed_mode)];
                    headers.emplace_back("X-Strix-Cluster-Mode", cluster_mode_name(executed_mode));
                }
            }
            content_type = head.header("content-type");
            for (const auto& h : head.headers)
                if (!hop_by_hop(h.first) && h.first != "content-type" && h.first != "cache-control"
                    && h.first != "x-accel-buffering")
                    headers.push_back(h);
            headers.emplace_back("X-Strix-Replica", std::to_string(replica));
            streaming = head.header("content-length").empty() && head.status != 204 && head.status != 304
                && request.method != "HEAD";
            if (!streaming) {
                for (const auto& h : head.headers) if (h.first == "cache-control") headers.push_back(h);
                return true;
            }
            started = true;
            event_stream = std::string_view(content_type).starts_with("text/event-stream");
            if (!response.begin_stream(status, content_type, headers)) { client_lost = true; return false; }
            return true;
        };
        sink.on_data = [&](std::string_view data) {
            if (refused || unverified || ownership_declined) return true;
            if (!streaming) { buffered.append(data); return true; }
            // Bytes alone say nothing about the phase: a worker writes its first event and progress comments while
            // it still prefills. Only a token event moves the request from the prefill ledger to decode.
            if (measured && event_stream && status >= 200 && status < 300 && events.feed(data) != 0U) {
                last_output = Clock::now();
                if (!placement.completion.first_token_seen) {
                    first_output = last_output;
                    placement.completion.first_token_seen = true;
                    // Release the prefill ledger on every route. Joint samples
                    // (including a later split) cannot train a local estimator.
                    const bool local = placed.mode != ClusterExecutionMode::lockstep_pair;
                    router_.first_token(replica, route, local ? elapsed_ms(dispatched, first_output) : 0.0);
                }
            }
            if (!response.write(data)) { client_lost = true; return false; }
            return true;
        };
        const auto result = http_exchange(out, sink);
        // A complete SSE generation stream gives one per-event sample: first to last token event over the events
        // in between. A body that is not an SSE stream has no token boundaries and gives none.
        if (result.ok && !client_lost && placement.completion.first_token_seen &&
            placed.mode != ClusterExecutionMode::lockstep_pair) {
            placement.completion.tokens = events.tokens();
            placement.completion.decode_ms = elapsed_ms(first_output, last_output);
        }
        if (measured && result.ok && !refused && !unverified && status >= 200 && status < 300 &&
            !placement.completion.first_token_seen)
            ++unmeasured_;
        placement.release();

        if (ownership_declined) {
            // The verified worker did no work. Keep it healthy and make at
            // most one local attempt, still subject to the same ownership gate.
            {
                const std::lock_guard lock(mutex_);
                ++ownership_declines_;
            }
            if (placed.ownership == "joint" && !route.local_only) {
                route.local_only = true;
                continue;
            }
            response.send(503, "application/json", error_body("overloaded_error", "rank ownership unavailable"),
                          {{"Retry-After", "1"}});
            return;
        }
        if (refused || unverified) {
            // Same quarantine as a failed status probe; the next sweep re-admits the worker only with the admitted
            // execution. Nothing of this attempt reached the client, so another replica may take the request.
            {
                const std::lock_guard lock(mutex_);
                (void)quarantine(replica, generation);
                ++(refused ? counters_[replica].refused : counters_[replica].unverified);
            }
            if (unverified && config_.cluster) {
                // Work may already have executed. Never replay it.
                response.send(502, "application/json", error_body("worker_error", "unverified cluster dispatch"));
                return;
            }
            excluded |= 1ULL << replica;
            ++retried_;
            continue;
        }

        if (!result.ok && !result.cancelled) {
#ifdef STRIX_REPLICA_PROXY_TEST_PAUSE
            if (!result.request_sent) STRIX_REPLICA_PROXY_TEST_PAUSE(before_connect_failure);
#endif
            {
                const std::lock_guard lock(mutex_);
                if (quarantine(replica, generation) && !result.request_sent) ++counters_[replica].failed;
            }
            // A different replica can take the request only if no bytes reached this one.
            if (!result.request_sent) {
                excluded |= 1ULL << replica;
                ++retried_;
                continue;
            }
        }
        {
            const std::lock_guard lock(mutex_);
            auto& c = counters_[replica];
            ++c.forwarded;
            if (reason == RouteReason::session) ++c.by_session;
            else if (reason == RouteReason::prefix) ++c.by_prefix;
            else ++c.by_load;
            if (!result.ok && !result.cancelled) ++c.failed;
            // A session command the worker carried out shows where the session lives (a router that restarted, or
            // whose binding was replaced, learns it again here). A refused command, or one for a session the
            // worker does not have (404), binds nothing.
            if (result.ok && status >= 200 && status < 300 && !route.session_key.empty() &&
                session_command_route(request) && generations_[replica] == generation)
                router_.bind_session(route.session_key, replica);
        }
        if (streaming) {
            // A stream cut by the replica ends here; the missing terminator tells the client it is incomplete.
            if (started && !client_lost) {
                if (!result.ok) throw std::runtime_error("replica stream ended before completion");
                response.end_stream();
            }
            return;
        }
        if (result.ok) response.send(status, content_type.empty() ? "application/octet-stream" : content_type, buffered, headers);
        else if (!result.cancelled && !response.client_gone())
            response.send(502, "application/json",
                error_body("api_error", "replica " + std::to_string(replica) + " failed: " + result.error),
                {{"X-Strix-Replica", std::to_string(replica)}});
        return;
    }
}

std::uint32_t ReplicaProxy::healthy_slots() const {
    const std::lock_guard lock(mutex_);
    std::uint64_t total = 0;
    for (const auto& s : states_) {
        if (s.healthy) total += s.capacity.slots_total;
    }
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(total, UINT32_MAX));
}

std::uint32_t ReplicaProxy::skeleton_cluster_slots() const {
    const std::lock_guard lock(mutex_);
    std::size_t healthy_count = 0;
    std::uint64_t total = 0;
    for (const auto& s : states_) {
        if (s.healthy) {
            ++healthy_count;
            total += s.capacity.slots_total;
        }
    }
    if (healthy_count < 2U) return 0U;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(total, UINT32_MAX));
}

RingLeaseGuard::RingLeaseGuard(ReplicaProxy* proxy, std::size_t primary, std::size_t peer,
                               std::uint64_t primary_gen, std::uint64_t peer_gen) noexcept
    : proxy_(proxy), primary_(primary), peer_(peer),
      primary_generation_(primary_gen), peer_generation_(peer_gen),
      held_mask_((proxy && primary < 64U && peer < 64U) ? ((1ULL << primary) | (1ULL << peer)) : 0U) {}

RingLeaseGuard::RingLeaseGuard(RingLeaseGuard&& other) noexcept
    : proxy_(std::exchange(other.proxy_, nullptr)),
      primary_(std::exchange(other.primary_, kNoReplica)),
      peer_(std::exchange(other.peer_, kNoReplica)),
      primary_generation_(std::exchange(other.primary_generation_, 0U)),
      peer_generation_(std::exchange(other.peer_generation_, 0U)),
      held_mask_(std::exchange(other.held_mask_, 0U)) {}

RingLeaseGuard& RingLeaseGuard::operator=(RingLeaseGuard&& other) noexcept {
    if (this == &other) return *this;
    release();
    proxy_ = std::exchange(other.proxy_, nullptr);
    primary_ = std::exchange(other.primary_, kNoReplica);
    peer_ = std::exchange(other.peer_, kNoReplica);
    primary_generation_ = std::exchange(other.primary_generation_, 0U);
    peer_generation_ = std::exchange(other.peer_generation_, 0U);
    held_mask_ = std::exchange(other.held_mask_, 0U);
    return *this;
}

RingLeaseGuard::~RingLeaseGuard() {
    release();
}

bool RingLeaseGuard::release_peer() noexcept {
    if (!proxy_ || peer_ >= 64U) return false;
    const std::uint64_t bit = 1ULL << peer_;
    if ((held_mask_ & bit) == 0U) return false;
    held_mask_ &= ~bit;
    proxy_->release_ring_lease_bits(bit);
    if (held_mask_ == 0U) proxy_ = nullptr;
    return true;
}

void RingLeaseGuard::release() noexcept {
    if (!proxy_ || held_mask_ == 0U) {
        proxy_ = nullptr;
        held_mask_ = 0U;
        return;
    }
    const std::uint64_t mask = std::exchange(held_mask_, 0U);
    ReplicaProxy* proxy = std::exchange(proxy_, nullptr);
    proxy->release_ring_lease_bits(mask);
}

void ReplicaProxy::release_ring_lease_bits(std::uint64_t mask) noexcept {
    if (mask == 0U) return;
    const std::lock_guard lock(mutex_);
    if ((ring_leased_mask_ & mask) == 0U) return;
    ring_leased_mask_ &= ~mask;
    capacity_changed();
}

RingLeaseGuard ReplicaProxy::try_acquire_ring_lease(std::size_t primary, std::size_t peer) {
    if (primary == peer || primary >= 64U || peer >= 64U) return {};
    const std::uint64_t pair_mask = (1ULL << primary) | (1ULL << peer);
    const std::lock_guard lock(mutex_);
    if (primary >= states_.size() || peer >= states_.size()) return {};
    if ((ring_leased_mask_ & pair_mask) != 0U) return {};
    const auto node_idle = [&](std::size_t r) {
        const auto& s = states_[r];
        if (!s.healthy || s.capacity.slots_total == 0U) return false;
        if (router_.inflight(r) != 0U) return false;
        const std::uint64_t external_busy = s.routed_at_probe
            ? (s.capacity.slots_busy > *s.routed_at_probe ? s.capacity.slots_busy - *s.routed_at_probe : 0U)
            : s.capacity.slots_busy;
        return external_busy == 0U && s.capacity.queue_depth == 0U;
    };
    if (!node_idle(primary) || !node_idle(peer)) return {};
    ring_leased_mask_ |= pair_mask;
    return RingLeaseGuard(this, primary, peer, generations_[primary], generations_[peer]);
}

std::uint64_t ReplicaProxy::ring_leased_mask() const noexcept {
    const std::lock_guard lock(mutex_);
    return ring_leased_mask_;
}

BranchDispatchFn make_cluster_branch_dispatch(ClusterBranchDispatchOptions options) {
    struct Shared {
        explicit Shared(ClusterBranchDispatchOptions o) : opts(std::move(o)) {}
        ClusterBranchDispatchOptions opts;
        std::mutex fallback_mutex;
        std::mutex& lock_ref() noexcept { return opts.router_mutex ? *opts.router_mutex : fallback_mutex; }
    };
    auto shared = std::make_shared<Shared>(std::move(options));
    return [shared](std::size_t branch_index, GenerationJob job) -> std::shared_ptr<GenerationTicket> {
        auto& opts = shared->opts;
        const auto is_local_leased = [&]() -> bool {
            if (opts.local_replica == kNoReplica || opts.local_replica >= 64U || !opts.leased_mask_provider) {
                return false;
            }
            const std::lock_guard lock(shared->lock_ref());
            return ((opts.leased_mask_provider() >> opts.local_replica) & 1U) != 0U;
        };
        if (!opts.router || !opts.states_provider || (!opts.worker_dispatch && !opts.local_queue)) {
            return (opts.local_queue && !is_local_leased()) ? opts.local_queue->submit(std::move(job)) : nullptr;
        }
        const std::vector<ReplicaState> states = opts.states_provider();
        if (states.size() != opts.router->replicas()) {
            return (opts.local_queue && !is_local_leased()) ? opts.local_queue->submit(std::move(job)) : nullptr;
        }
        std::size_t healthy_count = 0;
        for (const auto& s : states) {
            if (s.healthy) ++healthy_count;
        }
        // Single-node fallback: fewer than 2 healthy workers keeps exact local GenerationQueue path,
        // unless local_replica is currently held by an active ring lease.
        if (healthy_count < 2U && opts.local_queue != nullptr && !is_local_leased()) {
            return opts.local_queue->submit(std::move(job));
        }
        if (healthy_count == 0U) {
            return nullptr;
        }

        RouteRequest route;
        route.prompt_tokens = job.prompt.size();
        route.estimated_tokens = static_cast<std::uint64_t>(job.prompt.size()) + job.max_tokens;
        route.holds_slot = true;
        route.local_only = true;
        route.full_prompt = true;
        // Keep prompt_bytes and session_key empty so ReplicaRouter spreads sibling Skeleton
        // branches evenly across all healthy DP2/DPN workers by least load.

        std::uint64_t excluded = 0;
        const std::size_t max_attempts = states.size();
        for (std::size_t attempt = 0; attempt < max_attempts; ++attempt) {
            std::size_t replica = kNoReplica;
            bool replica_leased = false;
            {
                const std::lock_guard lock(shared->lock_ref());
                const std::uint64_t leased = opts.leased_mask_provider ? opts.leased_mask_provider() : 0U;
                if (leased != 0U) {
                    const auto effective_states = apply_ring_lease_capacity(states, leased);
                    replica = opts.router->place(route, effective_states, excluded);
                } else {
                    replica = opts.router->place(route, states, excluded);
                }
                if (replica != kNoReplica && replica < 64U && ((leased >> replica) & 1U) != 0U) {
                    opts.router->finished(replica, route);
                    if (opts.on_capacity_changed) opts.on_capacity_changed();
                    replica_leased = true;
                }
            }
            if (replica_leased) {
                excluded |= (1ULL << replica);
                continue;
            }
            if (replica == kNoReplica) return nullptr;

            auto release_slot = [shared, replica, route]() noexcept {
                const std::lock_guard lock(shared->lock_ref());
                shared->opts.router->finished(replica, route);
                if (shared->opts.on_capacity_changed) shared->opts.on_capacity_changed();
            };

            std::shared_ptr<GenerationTicket> worker_ticket;
            try {
                if (replica == opts.local_replica && opts.local_queue != nullptr) {
                    if (!is_local_leased()) {
                        worker_ticket = opts.local_queue->submit(job);
                    }
                } else if (opts.worker_dispatch) {
                    GenerationJob remote_job = job;
                    if (opts.local_replica != kNoReplica) {
                        remote_job.fork_frontier.reset();
                    }
                    worker_ticket = opts.worker_dispatch(replica, branch_index, std::move(remote_job));
                }
            } catch (...) {
                release_slot();
                throw;
            }
            if (!worker_ticket) {
                release_slot();
                if (replica < 64U) excluded |= (1ULL << replica);
                continue;
            }
            struct PlacementLease {
                PlacementLease(std::shared_ptr<GenerationTicket> t, std::function<void()> rel)
                    : ticket(std::move(t)), on_release(std::move(rel)) {}
                PlacementLease(const PlacementLease&) = delete;
                PlacementLease& operator=(const PlacementLease&) = delete;
                std::shared_ptr<GenerationTicket> ticket;
                std::function<void()> on_release;
                ~PlacementLease() {
                    ticket.reset();
                    if (on_release) on_release();
                }
            };
            auto lease = std::make_shared<PlacementLease>(std::move(worker_ticket), std::move(release_slot));
            return std::shared_ptr<GenerationTicket>(lease, lease->ticket.get());
        }
        return nullptr;
    };
}

namespace {

std::string build_branch_completion_json(const GenerationJob& job) {
    Json prompt_ids = Json::array();
    for (const auto id : job.prompt) {
        prompt_ids.push(Json(static_cast<std::uint64_t>(id)));
    }
    Json body = Json::object();
    body.set("prompt", std::move(prompt_ids));
    body.set("max_tokens", Json(static_cast<std::uint64_t>(job.max_tokens)));
    body.set("temperature", Json(job.sampling.temperature));
    if (job.sampling.top_p < 1.0) body.set("top_p", Json(job.sampling.top_p));
    if (job.sampling.top_k > 0U) body.set("top_k", Json(static_cast<std::uint64_t>(job.sampling.top_k)));
    if (job.sampling.min_p > 0.0) body.set("min_p", Json(job.sampling.min_p));
    if (job.sampling.seeded) body.set("seed", Json(job.sampling.seed));
    body.set("stream", Json(true));
    Json strix_opts = Json::object();
    strix_opts.set("skeleton", Json("off"));
    body.set("strix", std::move(strix_opts));
    return body.dump();
}

void apply_completion_payload(const Json& payload,
                              const ApiTokenizer& tokenizer,
                              std::uint64_t prompt_tokens,
                              GenerationTicket& ticket,
                              GenerationStats& stats,
                              std::string& payload_error,
                              bool& emitted_any) {
    if (!payload.is_object()) return;
    if (const auto* err = payload.find("error"); err && !err->is_null()) {
        if (err->is_object()) {
            if (const auto* msg = err->find("message"); msg && msg->is_string() && !msg->as_string().empty()) {
                payload_error = msg->as_string();
            } else if (const auto* type = err->find("type"); type && type->is_string() && !type->as_string().empty()) {
                payload_error = type->as_string();
            } else {
                payload_error = err->dump();
            }
        } else if (err->is_string() && !err->as_string().empty()) {
            payload_error = err->as_string();
        } else {
            payload_error = err->dump();
        }
        return;
    }
    if (const auto* choices = payload.find("choices"); choices && choices->is_array() && !choices->as_array().empty()) {
        const auto& choice = choices->as_array().front();
        if (choice.is_object()) {
            if (const auto* text = choice.find("text"); text && text->is_string() && !text->as_string().empty()) {
                const auto ids = tokenizer.encode(text->as_string(), false);
                if (!ids.empty()) {
                    emitted_any = true;
                    (void)ticket.publish_decode(prompt_tokens, ids);
                }
            }
            if (const auto* finish = choice.find("finish_reason");
                finish && finish->is_string() && !finish->as_string().empty()) {
                stats.finish = finish->as_string();
            }
        }
    }
    if (const auto* usage = payload.find("usage"); usage && usage->is_object()) {
        if (const auto* details = usage->find("prompt_tokens_details"); details && details->is_object()) {
            if (const auto* cached = details->find("cached_tokens"); cached && cached->is_number()) {
                const auto v = cached->as_int();
                if (v >= 0) stats.cached_tokens = static_cast<std::uint64_t>(v);
            }
        }
    }
}

} // namespace

BranchDispatchFn ReplicaProxy::make_skeleton_branch_dispatch(
    const ApiTokenizer& tokenizer,
    GenerationQueue* local_queue,
    std::size_t local_replica) {
    ClusterBranchDispatchOptions opts;
    opts.router = &router_;
    opts.router_mutex = &mutex_;
    opts.local_queue = local_queue;
    opts.local_replica = local_replica;
    opts.states_provider = [this] { return states(); };
    opts.leased_mask_provider = [this]() noexcept { return ring_leased_mask_; };
    opts.on_capacity_changed = [this] { capacity_changed(); };
    opts.worker_dispatch = [this, &tokenizer](std::size_t replica,
                                              std::size_t /*branch_index*/,
                                              GenerationJob job) -> std::shared_ptr<GenerationTicket> {
        struct TargetMetadata {
            bool ok = false;
            ReplicaEndpoint endpoint;
            std::string connect_host;
            std::string expect_worker;
            std::string expect_execution;
            std::string cluster_group;
            std::string cluster_peer;
            std::uint64_t generation = 0;
        };
        auto snapshot_target_locked = [this](std::size_t r) -> TargetMetadata {
            TargetMetadata m;
            if (r >= config_.replicas.size() || r >= states_.size() || !states_[r].healthy) return m;
            if (r < 64U && ((ring_leased_mask_ >> r) & 1U) != 0U) return m;
            m.ok = true;
            m.endpoint = config_.replicas[r];
            m.generation = r < generations_.size() ? generations_[r] : 0U;
            if (r < connect_hosts_.size()) m.connect_host = connect_hosts_[r];
            m.expect_worker = states_[r].worker_instance_id;
            m.expect_execution = !admitted_execution_.empty()
                ? admitted_execution_
                : (config_.cluster ? states_[r].execution_identity : std::string{});
            if (config_.cluster && !states_[r].cluster.group.empty()) {
                m.cluster_group = states_[r].cluster.group;
                std::size_t peer_idx = kNoReplica;
                for (std::size_t j = 0; j < states_.size(); ++j) {
                    if (j == r || states_[j].cluster.group != m.cluster_group) continue;
                    if (peer_idx == kNoReplica || states_[j].cluster.rank == 0) peer_idx = j;
                }
                if (peer_idx != kNoReplica) m.cluster_peer = states_[peer_idx].worker_instance_id;
            }
            return m;
        };

        TargetMetadata initial_target;
        std::size_t initial_healthy = 0;
        {
            const std::lock_guard lock(mutex_);
            initial_target = snapshot_target_locked(replica);
            for (const auto& s : states_) {
                if (s.healthy) ++initial_healthy;
            }
        }
        if (!initial_target.ok) return nullptr;

        std::string req_body = build_branch_completion_json(job);
        const std::uint64_t prompt_tokens = job.prompt.size();
        const std::uint64_t max_tokens = job.max_tokens;
        const int connect_timeout_ms = config_.connect_timeout_ms;
        const int idle_timeout_ms = config_.idle_timeout_ms;

        struct HttpBranchState {
            std::shared_ptr<GenerationTicket> ticket = std::make_shared<GenerationTicket>();
            std::atomic<bool> finished{false};
        };
        struct HttpBranchOwner {
            std::shared_ptr<HttpBranchState> state = std::make_shared<HttpBranchState>();
            std::thread thread;
            ~HttpBranchOwner() {
                if (!state->finished.load(std::memory_order_acquire)) {
                    state->ticket->cancel();
                }
                if (thread.joinable()) thread.join();
            }
        };

        auto owner = std::make_shared<HttpBranchOwner>();
        auto state = owner->state;
        owner->thread = std::thread([this, &tokenizer, state, replica, initial_healthy,
                                     target = std::move(initial_target),
                                     snapshot_target_locked = std::move(snapshot_target_locked),
                                     req_body = std::move(req_body),
                                     prompt_tokens, max_tokens, connect_timeout_ms, idle_timeout_ms]() mutable {
            GenerationStats stats;
            stats.prompt_tokens = prompt_tokens;
            stats.finish = "stop";
            std::string error;

            RouteRequest retry_route;
            retry_route.prompt_tokens = prompt_tokens;
            retry_route.estimated_tokens = prompt_tokens + max_tokens;
            retry_route.holds_slot = true;
            retry_route.local_only = true;
            retry_route.full_prompt = true;

            struct FailoverSlotGuard {
                ReplicaProxy& proxy;
                const RouteRequest& route;
                std::size_t replica = kNoReplica;
                void arm(std::size_t r) noexcept { replica = r; }
                void release() noexcept {
                    if (replica == kNoReplica) return;
                    const std::size_t r = replica;
                    replica = kNoReplica;
                    const std::lock_guard lock(proxy.mutex_);
                    proxy.router_.finished(r, route);
                    proxy.capacity_changed();
                }
                ~FailoverSlotGuard() { release(); }
            } failover_slot{*this, retry_route};

            std::size_t cur_replica = replica;
            std::uint64_t excluded = 0;
            std::size_t failover_hops = 0;
            const std::size_t max_failover_hops = initial_healthy > 1U ? initial_healthy - 1U : 0U;
            bool emitted_any = false;

            const auto try_failover = [&]() -> bool {
                if (emitted_any || state->ticket->cancelled() || failover_hops >= max_failover_hops) return false;
                if (cur_replica < 64U) excluded |= (1ULL << cur_replica);
                std::size_t next_replica = kNoReplica;
                TargetMetadata next_target;
                {
                    const std::lock_guard lock(mutex_);
                    // Release any prior in-thread failover slot before placing the next hop so
                    // multi-hop failover never leaks intermediate router slots.
                    if (failover_slot.replica != kNoReplica) {
                        const std::size_t prev = failover_slot.replica;
                        failover_slot.replica = kNoReplica;
                        router_.finished(prev, retry_route);
                        capacity_changed();
                    }
                    if (ring_leased_mask_ != 0U) {
                        const auto effective_states = apply_ring_lease_capacity(states_, ring_leased_mask_);
                        const std::uint64_t effective_excluded =
                            config_.slot_cap ? excluded : (excluded | ring_leased_mask_);
                        next_replica = router_.place(retry_route, effective_states, effective_excluded);
                    } else {
                        next_replica = router_.place(retry_route, states_, excluded);
                    }
                    if (next_replica != kNoReplica) {
                        next_target = snapshot_target_locked(next_replica);
                        if (!next_target.ok) {
                            router_.finished(next_replica, retry_route);
                            capacity_changed();
                            next_replica = kNoReplica;
                        }
                    }
                }
                if (next_replica == kNoReplica) return false;
                failover_slot.arm(next_replica);
                cur_replica = next_replica;
                target = std::move(next_target);
                ++failover_hops;
                ++retried_;
                return true;
            };

            for (;;) {
                HttpClientRequest req;
                req.host = target.endpoint.host;
                req.port = target.endpoint.port;
                req.connect_host = target.connect_host;
                req.method = "POST";
                req.target = "/v1/completions";
                req.body = req_body;
                req.connect_timeout_ms = connect_timeout_ms;
                req.idle_timeout_ms = idle_timeout_ms;
                req.headers.emplace_back("Content-Type", "application/json");
                req.headers.emplace_back("Accept", "text/event-stream");
                if (!target.expect_worker.empty()) {
                    req.headers.emplace_back(std::string(kExpectWorkerHeader), target.expect_worker);
                }
                if (!target.expect_execution.empty()) {
                    req.headers.emplace_back(std::string(kExpectExecutionHeader), target.expect_execution);
                }
                if (!target.cluster_group.empty()) {
                    req.headers.emplace_back(std::string(kClusterOwnershipHeader), "local");
                    req.headers.emplace_back(std::string(kClusterPeerHeader), target.cluster_peer);
                    req.headers.emplace_back(std::string(kClusterGroupHeader), target.cluster_group);
                }

                int status = 0;
                bool event_stream = false;
                bool refused = false;
                bool ownership_declined = false;
                bool ownership_verified = false;
                bool unverified = false;
                bool unverified_ownership = false;
                std::string stream_error;
                std::string buffered;
                std::string sse_line;
                std::string sse_data;
                bool sse_has_data = false;
                constexpr std::size_t kMaxBufferedBytes = 4ULL << 20U;

                const auto dispatch_sse_event = [&] {
                    if (!sse_has_data) return;
                    const std::string data = std::move(sse_data);
                    sse_data.clear();
                    sse_has_data = false;
                    if (data == "[DONE]") return;
                    try {
                        const Json payload = parse_json(data);
                        apply_completion_payload(payload, tokenizer, prompt_tokens, *state->ticket,
                                                 stats, stream_error, emitted_any);
                    } catch (const std::exception&) {
                        // Ignore malformed or non-JSON comment/progress payloads cleanly.
                    }
                };

                HttpClientSink sink;
                sink.cancelled = [&] { return state->ticket->cancelled(); };
                sink.on_head = [&](const HttpClientHead& head) {
                    status = head.status;
                    if (status == 409 && head.header(kRefusalHeader) == kRefusalClusterOwnership) {
                        ownership_declined = true;
                        ownership_verified = !target.cluster_group.empty() && !target.expect_worker.empty() &&
                            head.header(kAdmittedWorkerHeader) == target.expect_worker;
                        return true;
                    }
                    if (status == 409 && head.header(kRefusalHeader) == kRefusalWorkerIdentity) {
                        refused = true;
                        return true;
                    }
                    if (status >= 200 && status < 300) {
                        if (!target.expect_worker.empty() &&
                            head.header(kAdmittedWorkerHeader) != target.expect_worker) {
                            unverified = true;
                            return false;
                        }
                        if (!target.cluster_group.empty() &&
                            head.header(kAdmittedOwnershipHeader) != "local") {
                            unverified = true;
                            unverified_ownership = true;
                            return false;
                        }
                    }
                    const auto content_type = head.header("content-type");
                    event_stream = std::string_view(content_type).starts_with("text/event-stream");
                    return true;
                };
                sink.on_data = [&](std::string_view chunk) {
                    if (state->ticket->cancelled()) return false;
                    if (refused || ownership_declined || unverified) return true;
                    if (!event_stream || status < 200 || status >= 300) {
                        if (buffered.size() + chunk.size() <= kMaxBufferedBytes) buffered.append(chunk);
                        return true;
                    }
                    for (const char c : chunk) {
                        if (c != '\n') {
                            if (sse_line.size() < SseTokenEvents::kMaxFrameBytes) sse_line.push_back(c);
                            continue;
                        }
                        if (!sse_line.empty() && sse_line.back() == '\r') sse_line.pop_back();
                        if (sse_line.empty()) {
                            dispatch_sse_event();
                            if (!stream_error.empty()) return false;
                        } else if (sse_line.front() != ':') {
                            const auto colon = sse_line.find(':');
                            const auto name = std::string_view(sse_line).substr(0, colon);
                            auto value = (colon == std::string::npos)
                                ? std::string_view{}
                                : std::string_view(sse_line).substr(colon + 1U);
                            if (value.starts_with(' ')) value.remove_prefix(1);
                            if (name == "data") {
                                if (sse_has_data) sse_data.push_back('\n');
                                sse_data.append(value);
                                sse_has_data = true;
                            }
                        }
                        sse_line.clear();
                    }
                    return !state->ticket->cancelled() && stream_error.empty();
                };

                const auto result = http_exchange(req, sink);
                if (event_stream && sse_has_data && stream_error.empty() &&
                    !refused && !ownership_declined && !unverified && !state->ticket->cancelled()) {
                    dispatch_sse_event();
                }

                const bool cancelled = state->ticket->cancelled();
                if (cancelled) {
                    stats.finish = "cancelled";
                    break;
                }

                if (refused || ownership_declined) {
                    {
                        const std::lock_guard lock(mutex_);
                        if (refused || !ownership_verified) {
                            (void)quarantine(cur_replica, target.generation);
                        }
                        if (refused) {
                            if (cur_replica < counters_.size()) ++counters_[cur_replica].refused;
                        } else {
                            ++ownership_declines_;
                            if (!ownership_verified && cur_replica < counters_.size()) {
                                ++counters_[cur_replica].refused;
                            }
                        }
                    }
                    if (try_failover()) continue;
                    error = refused
                        ? ("replica " + std::to_string(cur_replica) + " refused worker identity")
                        : ("replica " + std::to_string(cur_replica) + " declined cluster ownership");
                    {
                        const std::lock_guard lock(mutex_);
                        if (cur_replica < counters_.size()) ++counters_[cur_replica].failed;
                    }
                    break;
                }

                if (unverified) {
                    {
                        const std::lock_guard lock(mutex_);
                        (void)quarantine(cur_replica, target.generation);
                        if (cur_replica < counters_.size()) {
                            ++counters_[cur_replica].unverified;
                            ++counters_[cur_replica].failed;
                        }
                    }
                    error = unverified_ownership
                        ? ("replica " + std::to_string(cur_replica) + " cluster ownership mismatch")
                        : ("replica " + std::to_string(cur_replica) + " worker identity mismatch");
                    break;
                }

                if (!stream_error.empty()) {
                    error = "replica " + std::to_string(cur_replica) + " stream error: " + stream_error;
                    {
                        const std::lock_guard lock(mutex_);
                        if (cur_replica < counters_.size()) {
                            ++counters_[cur_replica].forwarded;
                            ++counters_[cur_replica].by_load;
                            ++counters_[cur_replica].failed;
                        }
                    }
                    break;
                }

                if (!result.ok) {
                    bool counted_fail = false;
                    {
                        const std::lock_guard lock(mutex_);
                        const bool quarantined = quarantine(cur_replica, target.generation);
                        if (!result.request_sent && quarantined && cur_replica < counters_.size()) {
                            ++counters_[cur_replica].failed;
                            counted_fail = true;
                        }
                    }
                    if (!result.request_sent && try_failover()) continue;
                    error = "replica " + std::to_string(cur_replica) + " failed: " + result.error;
                    if (result.request_sent || !counted_fail) {
                        const std::lock_guard lock(mutex_);
                        if (cur_replica < counters_.size()) {
                            if (result.request_sent) {
                                ++counters_[cur_replica].forwarded;
                                ++counters_[cur_replica].by_load;
                            }
                            ++counters_[cur_replica].failed;
                        }
                    }
                    break;
                }

                if (status < 200 || status >= 300) {
                    error = "replica " + std::to_string(cur_replica) + " returned HTTP " + std::to_string(status);
                    if (!buffered.empty()) {
                        try {
                            const Json err_json = parse_json(buffered);
                            if (const auto* err_obj = err_json.find("error"); err_obj && err_obj->is_object()) {
                                if (const auto* msg = err_obj->find("message");
                                    msg && msg->is_string() && !msg->as_string().empty()) {
                                    error += ": " + msg->as_string();
                                }
                            }
                        } catch (const std::exception&) {
                            // Keep HTTP status error.
                        }
                    }
                } else if (!event_stream && !buffered.empty()) {
                    try {
                        const Json payload = parse_json(buffered);
                        apply_completion_payload(payload, tokenizer, prompt_tokens, *state->ticket,
                                                 stats, stream_error, emitted_any);
                        if (!stream_error.empty()) {
                            error = "replica " + std::to_string(cur_replica) + " error: " + stream_error;
                        }
                    } catch (const std::exception& e) {
                        error = std::string("replica ") + std::to_string(cur_replica) + " invalid JSON: " + e.what();
                    }
                }

                {
                    const std::lock_guard lock(mutex_);
                    if (cur_replica < counters_.size()) {
                        ++counters_[cur_replica].forwarded;
                        ++counters_[cur_replica].by_load;
                        if (!error.empty()) ++counters_[cur_replica].failed;
                    }
                }
                break;
            }

            if (!error.empty()) {
                stats.finish = "error";
            }
            failover_slot.release();
            state->finished.store(true, std::memory_order_release);
            state->ticket->finish(std::move(stats), std::move(error));
        });
        return std::shared_ptr<GenerationTicket>(owner, owner->state->ticket.get());
    };
    return make_cluster_branch_dispatch(std::move(opts));
}

} // namespace strix::serve
