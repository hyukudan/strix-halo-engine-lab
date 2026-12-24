#pragma once

// Opt-in server-side client for automatic RTX prefill offload (--rtx-prefill URL).
// Default strictly OFF (empty URL): zero connections, zero threads, zero behavior change.
// When enabled, issues POST /v1/prefill over a persistent HttpKeepAliveClient (TCP_NODELAY,
// 8 MiB SO_SNDBUF/SO_RCVBUF) telling the RTX prefill service to stream its state into this
// node's import endpoint. Any network, timeout, HTTP or parse failure logs a concise notice
// and returns false so the caller falls back cleanly to local prefill.

#include "strix/serve/http_client.hpp"
#include "strix/serve/json.hpp"

#include <atomic>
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

namespace strix::serve {

struct RtxPrefillOffloadConfig {
    std::string url;                      // e.g. "http://192.168.1.50:8090" (empty = OFF)
    std::uint32_t min_tokens = 2048;      // minimum uncached prompt tokens to offload
    int timeout_s = 120;                  // socket timeout per prefill request
    std::string handoff_url;              // explicit local import URL (optional; else derived from bound listener)
    std::string api_key;                  // optional Bearer key for RTX prefill service
    std::string handoff_api_key;          // optional Bearer key RTX passes back to this node's import route
    std::string codec;                    // optional Qwen handoff codec ("bp-v1"|"identity")
    bool local_rows_auto = false;         // optional Qwen cooperative split ("local_rows":"auto")
};

class RtxPrefillClient {
public:
    explicit RtxPrefillClient(RtxPrefillOffloadConfig config) : config_(std::move(config)) {
        if (config_.url.empty()) return;
        const auto parsed = parse_http_url(config_.url);
        const std::string host = parsed.host.find(':') == std::string::npos ? parsed.host : "[" + parsed.host + "]";
        origin_ = "http://" + host + ":" + parsed.port;
        prefill_path_ = (parsed.path.empty() || parsed.path == "/") ? std::string("/v1/prefill") : parsed.path;
        if (!config_.handoff_url.empty()) {
            (void)parse_http_url(config_.handoff_url);
            handoff_url_ = config_.handoff_url;
        }
        if (config_.timeout_s <= 0) config_.timeout_s = 120;
    }

    RtxPrefillClient(const RtxPrefillClient&) = delete;
    RtxPrefillClient& operator=(const RtxPrefillClient&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return !origin_.empty(); }
    [[nodiscard]] std::uint32_t min_tokens() const noexcept { return config_.min_tokens; }
    [[nodiscard]] const std::string& origin() const noexcept { return origin_; }

    // Sets the local import callback URL from the bound HTTP listener unless an explicit
    // --rtx-prefill-handoff URL was configured.
    void set_default_handoff_origin(std::string_view bind_address, std::uint16_t port, std::string_view path) {
        const std::lock_guard lock(handoff_mu_);
        if (!handoff_url_.empty() || port == 0U) return;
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
    // decline with route="local". Never throws: any error logs to stderr and returns false for local fallback.
    [[nodiscard]] bool try_prefill(std::span<const std::uint32_t> prompt, std::uint64_t uncached_tokens,
        std::optional<std::uint64_t> reserve_tokens = std::nullopt, std::uint32_t align_block_rows = 0,
        std::string* error_out = nullptr) noexcept {
        if (error_out) error_out->clear();
        if (!enabled() || prompt.size() < 2U || uncached_tokens < config_.min_tokens) return false;
        std::string handoff;
        {
            const std::lock_guard lock(handoff_mu_);
            handoff = handoff_url_;
        }
        if (handoff.empty()) return false;
        const std::size_t send_count = choose_offload_tokens(prompt.size(), align_block_rows);
        if (send_count < 2U || send_count < config_.min_tokens) return false;
        const auto slice = prompt.first(send_count);
        try {
            std::string body;
            body.reserve(slice.size() * 7U + handoff.size() + 128U);
            body += "{\"tokens\":[";
            for (std::size_t i = 0; i < slice.size(); ++i) {
                if (i) body += ',';
                body += std::to_string(slice[i]);
            }
            body += "],\"handoff\":";
            body += Json(handoff).dump();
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
            if (config_.local_rows_auto) body += ",\"local_rows\":\"auto\"";
            body += '}';

            HttpKeepAliveClient::Headers headers{{"Content-Type", "application/json"}};
            if (!config_.api_key.empty()) headers.emplace_back("Authorization", "Bearer " + config_.api_key);

            std::pair<int, std::string> reply;
            {
                const std::lock_guard lock(client_mu_);
                if (!client_) client_ = std::make_unique<HttpKeepAliveClient>(origin_, config_.timeout_s);
                reply = client_->post(prefill_path_, headers, std::string_view(body));
            }
            if (reply.first != 200) {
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
            fallbacks_.fetch_add(1U, std::memory_order_relaxed);
            if (error_out) *error_out = e.what();
            std::fprintf(stderr, "rtx-prefill: %s%s failed (%s); falling back to local prefill\n",
                origin_.c_str(), prefill_path_.c_str(), e.what());
            return false;
        } catch (...) {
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

private:
    RtxPrefillOffloadConfig config_;
    std::string origin_;
    std::string prefill_path_;
    mutable std::mutex handoff_mu_;
    std::string handoff_url_;
    std::mutex client_mu_;
    std::unique_ptr<HttpKeepAliveClient> client_;
    std::atomic<std::uint64_t> offloaded_{0};
    std::atomic<std::uint64_t> fallbacks_{0};
    std::atomic<std::uint64_t> local_declines_{0};
};

}  // namespace strix::serve
