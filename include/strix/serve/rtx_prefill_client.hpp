#pragma once

// Opt-in server-side client for automatic RTX prefill offload (--rtx-prefill URL).
// Default strictly OFF (empty URL): zero connections, zero threads, zero behavior change.
// When enabled, issues POST /v1/prefill over a persistent HttpKeepAliveClient (TCP_NODELAY,
// 8 MiB SO_SNDBUF/SO_RCVBUF) telling the RTX prefill service to stream its state into this
// node's import endpoint. Uses a bounded non-blocking in-flight limit (try-acquire -> immediate
// local fallback) and a brief failure cool-down so a slow or hung RTX service never blocks
// HTTP request threads. Any network, timeout, HTTP or parse failure logs a concise notice
// and returns false so the caller falls back cleanly to local prefill.

#include "strix/serve/http_client.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::serve {

namespace rtx_detail {

[[nodiscard]] inline std::string_view strip_brackets(std::string_view host) noexcept {
    if (host.size() >= 2U && host.front() == '[' && host.back() == ']')
        return host.substr(1U, host.size() - 2U);
    return host;
}

[[nodiscard]] inline std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return out;
}

[[nodiscard]] inline bool is_ipv4_loopback(std::string_view s) noexcept {
    std::uint32_t octets[4]{};
    std::size_t pos = 0;
    for (int i = 0; i < 4; ++i) {
        const std::size_t dot = (i < 3) ? s.find('.', pos) : s.size();
        if (dot == std::string_view::npos || dot <= pos) return false;
        const auto part = s.substr(pos, dot - pos);
        if (part.find_first_not_of("0123456789") != std::string_view::npos) return false;
        std::uint32_t v = 0;
        const auto res = std::from_chars(part.data(), part.data() + part.size(), v);
        if (res.ec != std::errc{} || res.ptr != part.data() + part.size() || v > 255U) return false;
        octets[i] = v;
        pos = dot + 1U;
    }
    return pos == s.size() + 1U && octets[0] == 127U;
}

[[nodiscard]] inline bool is_ipv6_all_zero_or_loopback(std::string_view s, bool want_loopback) noexcept {
    // Strip optional zone id (%eth0).
    if (const auto pct = s.find('%'); pct != std::string_view::npos) s = s.substr(0, pct);
    if (s.empty()) return false;
    // Handle IPv4-mapped loopback ::ffff:127.x.y.z
    if (want_loopback) {
        constexpr std::string_view kV4Mapped = "::ffff:";
        if (s.size() > kV4Mapped.size() && s.substr(0, kV4Mapped.size()) == kV4Mapped)
            return is_ipv4_loopback(s.substr(kV4Mapped.size()));
    }
    // Parse standard IPv6 hex groups with optional single "::".
    std::uint16_t groups[8]{};
    int left = 0, right = 0;
    bool seen_double = false;
    std::uint16_t right_groups[8]{};
    std::size_t pos = 0;
    if (s.starts_with("::")) {
        seen_double = true;
        pos = 2U;
    } else if (s.front() == ':') {
        return false;
    }
    while (pos < s.size()) {
        const std::size_t colon = s.find(':', pos);
        const std::size_t end = (colon == std::string_view::npos) ? s.size() : colon;
        const auto part = s.substr(pos, end - pos);
        if (part.empty() || part.size() > 4U) return false;
        std::uint32_t v = 0;
        const auto res = std::from_chars(part.data(), part.data() + part.size(), v, 16);
        if (res.ec != std::errc{} || res.ptr != part.data() + part.size() || v > 0xffffU) return false;
        if (!seen_double) {
            if (left >= 8) return false;
            groups[left++] = static_cast<std::uint16_t>(v);
        } else {
            if (right >= 8) return false;
            right_groups[right++] = static_cast<std::uint16_t>(v);
        }
        if (colon == std::string_view::npos) break;
        if (colon + 1U < s.size() && s[colon + 1U] == ':') {
            if (seen_double) return false;
            seen_double = true;
            pos = colon + 2U;
            if (pos == s.size()) break;
        } else {
            pos = colon + 1U;
            if (pos == s.size()) return false;
        }
    }
    if (seen_double) {
        if (left + right > 7) return false;
        for (int i = 0; i < right; ++i) groups[8 - right + i] = right_groups[i];
    } else if (left != 8) {
        return false;
    }
    for (int i = 0; i < 7; ++i)
        if (groups[i] != 0U) return false;
    return groups[7] == (want_loopback ? 1U : 0U);
}

[[nodiscard]] inline bool is_loopback_host(std::string_view host) {
    const std::string s = lower_ascii(strip_brackets(host));
    if (s == "localhost" || s == "localhost.") return true;
    if (is_ipv4_loopback(s)) return true;
    return is_ipv6_all_zero_or_loopback(s, true);
}

[[nodiscard]] inline bool is_wildcard_bind(std::string_view bind_address) {
    if (bind_address.empty()) return true;
    const std::string s = lower_ascii(strip_brackets(bind_address));
    if (s.empty() || s == "0.0.0.0" || s == "*") return true;
    return is_ipv6_all_zero_or_loopback(s, false);
}

// Strips a trailing "/v2" path segment (with optional trailing '/') from an HTTP URL to derive
// the legacy monolithic v1 endpoint URL. Returns empty string if url does not end in "/v2".
[[nodiscard]] inline std::string strip_v2_suffix_url(std::string_view url) {
    const auto scheme = url.find("://");
    const std::size_t path_begin = (scheme == std::string_view::npos) ? 0U : url.find('/', scheme + 3U);
    if (path_begin == std::string_view::npos) return {};
    const auto suffix_pos = url.find_first_of("?#", path_begin);
    std::string_view path = (suffix_pos == std::string_view::npos)
        ? url.substr(path_begin)
        : url.substr(path_begin, suffix_pos - path_begin);
    const std::string_view tail = (suffix_pos == std::string_view::npos) ? std::string_view{} : url.substr(suffix_pos);
    while (!path.empty() && path.back() == '/') path.remove_suffix(1U);
    if (path != "/v2" && !path.ends_with("/v2")) return {};
    path.remove_suffix(3U);
    std::string out(url.substr(0, path_begin));
    if (path.empty()) out += '/';
    else out += path;
    out += tail;
    return out;
}

// Returns true only when a remote prefill service rejected a v2 handoff because it is v1-only
// (e.g. posted monolithically to /admin/import-state/v2 and received HTTP 404/405, or explicitly
// refused the v2 protocol). Never returns true on transient busy/503 or downstream v2 handoff errors
// ("v2 handoff:") such as identity mismatch (409) or receiver slot pressure (503).
[[nodiscard]] inline bool is_v2_unsupported_reply(int status, std::string_view body) {
    if (status == 200 || status == 401 || status == 403 || status == 413 || status == 500 || status == 503)
        return false;
    const std::string lower = lower_ascii(body);
    if (lower.find("v2 handoff:") != std::string::npos) return false;
    if (status == 404 || status == 405 || status == 501) return true;
    if (status == 400) {
        return lower.find("handoff_protocol") != std::string::npos ||
               lower.find("protocol") != std::string::npos ||
               lower.find("v2") != std::string::npos;
    }
    if (status == 502) {
        if (lower.find("http 404") != std::string::npos || lower.find("http 405") != std::string::npos ||
            lower.find("not found") != std::string::npos)
            return true;
        if (lower.find("v2") != std::string::npos &&
            (lower.find("unsupported") != std::string::npos || lower.find("not supported") != std::string::npos ||
             lower.find("unknown") != std::string::npos))
            return true;
    }
    return false;
}

}  // namespace rtx_detail

struct RtxPrefillOffloadConfig {
    std::string url;                      // e.g. "http://192.168.1.50:8090" (empty = OFF)
    std::uint32_t min_tokens = 2048;      // minimum uncached prompt tokens to offload
    int timeout_s = 120;                  // socket timeout per prefill request
    std::string handoff_url;              // explicit local import URL (optional; else derived from bound listener)
    std::string api_key;                  // optional Bearer key for RTX prefill service
    std::string handoff_api_key;          // optional Bearer key RTX passes back to this node's import route
    std::string codec;                    // optional Qwen handoff codec ("bp-v1"|"identity")
    bool local_rows_auto = false;         // optional Qwen cooperative split ("local_rows":"auto")
    std::uint32_t max_in_flight = 1;      // non-blocking concurrency cap; excess requests fall back locally immediately
    std::uint32_t failure_cooldown_ms = 5000;  // brief cool-down after transport/HTTP failure (0 = disabled)
    std::string handoff_protocol;         // optional handoff protocol hint (e.g. "v2"); empty omits field
    bool auto_v1_fallback = false;        // auto-downgrade /v2 handoff to v1 if remote service rejects v2 as unsupported
};

class RtxPrefillClient {
public:
    explicit RtxPrefillClient(RtxPrefillOffloadConfig config) : config_(std::move(config)) {
        if (config_.url.empty()) return;
        const auto parsed = parse_http_url(config_.url);
        rtx_host_ = parsed.host;
        remote_rtx_host_ = !rtx_detail::is_loopback_host(rtx_host_);
        const std::string host = parsed.host.find(':') == std::string::npos ? parsed.host : "[" + parsed.host + "]";
        origin_ = "http://" + host + ":" + parsed.port;
        prefill_path_ = (parsed.path.empty() || parsed.path == "/") ? std::string("/v1/prefill") : parsed.path;
        if (!config_.handoff_url.empty()) {
            (void)parse_http_url(config_.handoff_url);
            handoff_url_ = config_.handoff_url;
            explicit_handoff_ = true;
        }
        handoff_protocol_ = config_.handoff_protocol;
        if (config_.timeout_s <= 0) config_.timeout_s = 120;
        if (config_.max_in_flight == 0U) config_.max_in_flight = 1U;
    }

    RtxPrefillClient(const RtxPrefillClient&) = delete;
    RtxPrefillClient& operator=(const RtxPrefillClient&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return !origin_.empty(); }
    [[nodiscard]] std::uint32_t min_tokens() const noexcept { return config_.min_tokens; }
    [[nodiscard]] const std::string& origin() const noexcept { return origin_; }

    // Startup guard: when --rtx-prefill targets a non-loopback host and --rtx-prefill-handoff is omitted,
    // a wildcard or loopback bind address would advertise loopback to the remote host (sending state and
    // any Bearer key to the remote host's own loopback). Refuse early at startup.
    static void validate_handoff_for_bind(std::string_view rtx_url, std::string_view handoff_url,
        std::string_view bind_address, std::string_view path = "/admin/rtx-import") {
        if (rtx_url.empty() || !handoff_url.empty()) return;
        const auto parsed = parse_http_url(std::string(rtx_url));
        if (!rtx_detail::is_loopback_host(parsed.host) &&
            (rtx_detail::is_wildcard_bind(bind_address) || rtx_detail::is_loopback_host(bind_address))) {
            const std::string shown_bind = bind_address.empty() ? "0.0.0.0" : std::string(bind_address);
            throw std::invalid_argument(
                "--rtx-prefill targets non-loopback host '" + parsed.host + "' while the HTTP listener binds '" +
                shown_bind + "' and --rtx-prefill-handoff is unset; pass --rtx-prefill-handoff http://<reachable-host>:<port>" +
                std::string(path) + " or bind a non-loopback address");
        }
    }

    void validate_handoff_for_bind(std::string_view bind_address, std::string_view path = "/admin/rtx-import") const {
        if (!enabled() || explicit_handoff_) return;
        if (remote_rtx_host_ &&
            (rtx_detail::is_wildcard_bind(bind_address) || rtx_detail::is_loopback_host(bind_address))) {
            const std::string shown_bind = bind_address.empty() ? "0.0.0.0" : std::string(bind_address);
            throw std::invalid_argument(
                "--rtx-prefill targets non-loopback host '" + rtx_host_ + "' while the HTTP listener binds '" +
                shown_bind + "' and --rtx-prefill-handoff is unset; pass --rtx-prefill-handoff http://<reachable-host>:<port>" +
                std::string(path) + " or bind a non-loopback address");
        }
    }

    // Sets the local import callback URL from the bound HTTP listener unless an explicit
    // --rtx-prefill-handoff URL was configured. Throws std::invalid_argument if a remote RTX
    // service would be given a loopback handoff URL.
    void set_default_handoff_origin(std::string_view bind_address, std::uint16_t port, std::string_view path) {
        const std::lock_guard lock(handoff_mu_);
        if (!handoff_url_.empty()) return;
        validate_handoff_for_bind(bind_address, path);
        if (port == 0U) return;
        std::string host;
        if (bind_address.empty() || bind_address == "0.0.0.0") host = "127.0.0.1";
        else if (bind_address == "::" || bind_address == "[::]") host = "[::1]";
        else if (bind_address.find(':') != std::string_view::npos && bind_address.front() != '[')
            host = "[" + std::string(bind_address) + "]";
        else host = std::string(bind_address);
        handoff_url_ = "http://" + host + ":" + std::to_string(port) + std::string(path);
    }

    [[nodiscard]] std::string handoff_url() const {
        const std::lock_guard lock(handoff_mu_);
        return handoff_url_;
    }

    [[nodiscard]] std::string handoff_protocol() const {
        const std::lock_guard lock(handoff_mu_);
        return handoff_protocol_;
    }

    // For Qwen (whose producer exports position = tokens.size() - 1): when a prefix cache block size
    // is active and the unaligned tail is small (<= max_align_trim), trims tokens so the imported state
    // lands squarely on a cache block boundary and Turn 2+ hits HipPrefixStateCache.
    [[nodiscard]] static std::size_t choose_offload_tokens(std::size_t prompt_tokens, std::uint32_t align_block_rows,
        std::uint32_t max_align_trim = 256U) noexcept {
        if (!align_block_rows || prompt_tokens <= std::size_t{align_block_rows} + 1U) return prompt_tokens;
        const std::size_t pos = prompt_tokens - 1U;
        const std::size_t rem = pos % align_block_rows;
        if (rem > 0U && rem <= max_align_trim) return pos - rem + 1U;
        return prompt_tokens;
    }

    // Fail-safe offload attempt: returns true iff the remote RTX service answered HTTP 200 and did not
    // decline with route="local". Non-blocking admission: if max_in_flight remote prefills are already
    // active or the client is in failure cool-down, returns false immediately for local fallback.
    // Never throws: any error logs to stderr and returns false for local fallback.
    [[nodiscard]] bool try_prefill(std::span<const std::uint32_t> prompt, std::uint64_t uncached_tokens,
        std::optional<std::uint64_t> reserve_tokens = std::nullopt, std::uint32_t align_block_rows = 0,
        std::string* error_out = nullptr) noexcept {
        if (error_out) error_out->clear();
        if (!enabled() || prompt.size() < 2U || uncached_tokens < config_.min_tokens) return false;
        std::string handoff;
        std::string protocol;
        {
            const std::lock_guard lock(handoff_mu_);
            handoff = handoff_url_;
            protocol = handoff_protocol_;
        }
        if (handoff.empty()) return false;
        const std::size_t send_count = choose_offload_tokens(prompt.size(), align_block_rows);
        if (send_count < 2U || send_count < config_.min_tokens) return false;

        std::unique_ptr<HttpKeepAliveClient> client;
        {
            const std::lock_guard lock(state_mu_);
            const auto now = std::chrono::steady_clock::now();
            if (config_.failure_cooldown_ms > 0U && now < cooldown_until_) {
                cooldown_skips_.fetch_add(1U, std::memory_order_relaxed);
                if (error_out) *error_out = "cooldown";
                return false;
            }
            if (in_flight_ >= config_.max_in_flight) {
                busy_skips_.fetch_add(1U, std::memory_order_relaxed);
                if (error_out) *error_out = "busy";
                return false;
            }
            ++in_flight_;
            if (!idle_clients_.empty()) {
                client = std::move(idle_clients_.back());
                idle_clients_.pop_back();
            }
        }

        bool healthy = false;
        bool trigger_cooldown = false;
        struct InFlightGuard {
            RtxPrefillClient* self;
            std::unique_ptr<HttpKeepAliveClient>& client;
            bool& healthy;
            bool& trigger_cooldown;
            ~InFlightGuard() noexcept {
                const std::lock_guard lock(self->state_mu_);
                if (self->in_flight_ > 0U) --self->in_flight_;
                if (healthy && client && self->idle_clients_.size() < self->config_.max_in_flight)
                    self->idle_clients_.push_back(std::move(client));
                if (trigger_cooldown && self->config_.failure_cooldown_ms > 0U) {
                    const auto until = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(self->config_.failure_cooldown_ms);
                    if (until > self->cooldown_until_) self->cooldown_until_ = until;
                }
            }
        } guard{this, client, healthy, trigger_cooldown};

        const auto slice = prompt.first(send_count);
        try {
            const auto build_body = [&](const std::string& target_handoff, const std::string& target_protocol) {
                std::string body;
                body.reserve(slice.size() * 7U + target_handoff.size() + 160U);
                body += "{\"tokens\":[";
                for (std::size_t i = 0; i < slice.size(); ++i) {
                    if (i) body += ',';
                    body += std::to_string(slice[i]);
                }
                body += "],\"handoff\":";
                body += Json(target_handoff).dump();
                if (!config_.handoff_api_key.empty()) {
                    body += ",\"api_key\":";
                    body += Json(config_.handoff_api_key).dump();
                }
                if (reserve_tokens) {
                    body += ",\"reserve_tokens\":";
                    body += std::to_string(*reserve_tokens);
                }
                if (!config_.codec.empty()) {
                    body += ",\"handoff_codec\":";
                    body += Json(config_.codec).dump();
                }
                if (!target_protocol.empty()) {
                    body += ",\"handoff_protocol\":";
                    body += Json(target_protocol).dump();
                }
                if (config_.local_rows_auto) body += ",\"local_rows\":\"auto\"";
                body += '}';
                return body;
            };

            HttpKeepAliveClient::Headers headers{{"Content-Type", "application/json"}};
            if (!config_.api_key.empty()) headers.emplace_back("Authorization", "Bearer " + config_.api_key);

            if (!client) client = std::make_unique<HttpKeepAliveClient>(origin_, config_.timeout_s);
            const std::string body = build_body(handoff, protocol);
            auto reply = client->post(prefill_path_, headers, std::string_view(body));
            healthy = true;
            if (reply.first != 200 && config_.auto_v1_fallback) {
                const std::string v1_url = rtx_detail::strip_v2_suffix_url(handoff);
                const bool targeting_v2 = (protocol == "v2") || !v1_url.empty();
                if (targeting_v2 && rtx_detail::is_v2_unsupported_reply(reply.first, reply.second)) {
                    const std::string next_url = v1_url.empty() ? handoff : v1_url;
                    {
                        const std::lock_guard lock(handoff_mu_);
                        if (handoff_url_ == handoff) {
                            handoff_url_ = next_url;
                            handoff_protocol_.clear();
                        }
                    }
                    v1_fallbacks_.fetch_add(1U, std::memory_order_relaxed);
                    std::fprintf(stderr, "rtx-prefill: %s%s rejected v2 handoff (HTTP %d); falling back to v1 %s\n",
                        origin_.c_str(), prefill_path_.c_str(), reply.first, next_url.c_str());
                    const std::string v1_body = build_body(next_url, {});
                    healthy = false;
                    reply = client->post(prefill_path_, headers, std::string_view(v1_body));
                    healthy = true;
                }
            }
            if (reply.first != 200) {
                trigger_cooldown = true;
                const std::string why = "HTTP " + std::to_string(reply.first);
                fallbacks_.fetch_add(1U, std::memory_order_relaxed);
                if (error_out) *error_out = why;
                std::fprintf(stderr, "rtx-prefill: %s%s answered %s; falling back to local prefill\n",
                    origin_.c_str(), prefill_path_.c_str(), why.c_str());
                return false;
            }
            if (!reply.second.empty()) {
                const auto parsed = parse_json(reply.second);
                if (parsed.is_object()) {
                    if (const auto* route = parsed.find("route"); route && route->is_string() && route->as_string() == "local") {
                        local_declines_.fetch_add(1U, std::memory_order_relaxed);
                        return false;
                    }
                }
            }
            offloaded_.fetch_add(1U, std::memory_order_relaxed);
            return true;
        } catch (const std::exception& e) {
            trigger_cooldown = true;
            fallbacks_.fetch_add(1U, std::memory_order_relaxed);
            if (error_out) *error_out = e.what();
            std::fprintf(stderr, "rtx-prefill: %s%s failed (%s); falling back to local prefill\n",
                origin_.c_str(), prefill_path_.c_str(), e.what());
            return false;
        } catch (...) {
            trigger_cooldown = true;
            fallbacks_.fetch_add(1U, std::memory_order_relaxed);
            if (error_out) *error_out = "unknown error";
            std::fprintf(stderr, "rtx-prefill: %s%s failed; falling back to local prefill\n",
                origin_.c_str(), prefill_path_.c_str());
            return false;
        }
    }

    [[nodiscard]] std::uint64_t offloaded() const noexcept { return offloaded_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t fallbacks() const noexcept { return fallbacks_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t local_declines() const noexcept { return local_declines_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t busy_skips() const noexcept { return busy_skips_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t cooldown_skips() const noexcept { return cooldown_skips_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::uint64_t v1_fallbacks() const noexcept { return v1_fallbacks_.load(std::memory_order_relaxed); }

private:
    RtxPrefillOffloadConfig config_;
    std::string rtx_host_;
    bool remote_rtx_host_ = false;
    bool explicit_handoff_ = false;
    std::string origin_;
    std::string prefill_path_;
    mutable std::mutex handoff_mu_;
    std::string handoff_url_;
    std::string handoff_protocol_;
    mutable std::mutex state_mu_;
    std::uint32_t in_flight_ = 0;
    std::chrono::steady_clock::time_point cooldown_until_{};
    std::vector<std::unique_ptr<HttpKeepAliveClient>> idle_clients_;
    std::atomic<std::uint64_t> offloaded_{0};
    std::atomic<std::uint64_t> fallbacks_{0};
    std::atomic<std::uint64_t> local_declines_{0};
    std::atomic<std::uint64_t> busy_skips_{0};
    std::atomic<std::uint64_t> cooldown_skips_{0};
    std::atomic<std::uint64_t> v1_fallbacks_{0};
};

}  // namespace strix::serve
