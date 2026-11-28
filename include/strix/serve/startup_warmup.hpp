#pragma once
// Server start warm-up: one synthetic prompt through the engine's own request path before the server listens.
//
// A server's request path grows device memory on first use: prefill scratch per row class, route tables, draft-head
// buffers. Without a warm-up the FIRST request of each row class pays those allocations on its time to first token
// (on a unified-memory node each allocation reclaims page cache: tens to hundreds of milliseconds each) and every
// repeat of the same size does not. The warm-up runs ONE prompt of the server's prefill tile T (its largest prefill
// unit: the scratch only grows, so every later prompt whose units are at most T rows fits) and one output token, keeps
// nothing (no prefix store, no drafting, no conversation), and is timed as its own start phase.
//
// Exactness: later requests run the same arithmetic on the same buffers (bitwise lever); the cost is one T-row
// prompt at start. Not covered: growth that depends on the context position a prompt reaches (prompts longer than T
// reach positions the warm-up did not); a full-context warm-up would cost a full-context prefill at every start. Nor
// data that depends on the token ids: file-backed per-token rows the memory cannot keep resident are still read on
// the first request that uses those tokens.
// Default on: unset or STRIX_SERVE_WARMUP=1 warms the request path; STRIX_SERVE_WARMUP=0 keeps the lazy start.
// Receipt (Qwen HIP batched serve, gfx1151, 8 slots, every slot built at start, same token ids in every request and
// cohort, two starts): the first 2,136-token prompt 915..920 tok/s against 450..952 lazily, the first 4- and
// 8-request cohorts 60.7..64.5 / 69.0..70.8 tok/s against 29..40 / 23..35 (a repeated 8-request cohort 71..73), and
// the server listens sooner (77 s against 81..142 s: the warm-up's prefill pages the file-backed tensors in, so the
// start re-warm reads 1.5..5 s instead of 30..88 s).
//
// Failure (bounded fail-open): the warm-up is one request of bounded size (at most T prompt rows and `outputs` tokens).
// When the request path reports that request as failed (StartupWarmupFailed: the runner finished it with an error, as
// it would a client request, and keeps serving), the server still starts, lazily, and the start line says so: the
// first requests then pay the first-use growth as without the warm-up. Any other exception out of the request path
// (an engine fault, not a failed request) still fails the start: the first request would meet the same fault.

#include "strix/lever.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::serve {

inline constexpr lever::Decl startup_warmup_lever{
    "serve-startup-warmup", "STRIX_SERVE_WARMUP", lever::Exactness::bitwise, true, {}, {},
    "server start, first-use request-path scratch sized before listening (docs/toggles.md)"};

[[nodiscard]] inline bool startup_warmup_enabled() { return lever::select(startup_warmup_lever, {}).on; }

inline constexpr lever::Decl startup_cohort_warmup_lever{
    "serve-startup-cohort-warmup", "STRIX_SERVE_COHORT_WARMUP", lever::Exactness::bitwise, true, {}, {},
    "server start, warm a decode round across already built slots (docs/toggles.md)"};

[[nodiscard]] inline bool startup_cohort_warmup_enabled() {
    return lever::select(startup_cohort_warmup_lever, {}).on;
}

struct StartupWarmupPlan {
    std::uint32_t rows = 0;      // prompt rows of the warm-up (0: no warm-up)
    std::uint32_t outputs = 0;   // generated tokens of the warm-up
    std::string_view reason{};   // why there is no warm-up, or "tile"/"context" for what bounded the rows
    std::size_t lanes = 1;
};

// rows = min(T, context - 1 - outputs): a prompt must leave room for its output tokens inside the context.
[[nodiscard]] constexpr StartupWarmupPlan plan_startup_warmup(bool enabled, std::uint64_t tile_rows,
                                                              std::uint64_t context_tokens, std::uint32_t outputs = 1U) {
    if (!enabled) return {0U, 0U, "off"};
    if (tile_rows == 0U) return {0U, 0U, "no prefill tile"};
    const std::uint64_t room = context_tokens > std::uint64_t{outputs} + 1U ? context_tokens - outputs - 1U : 0U;
    if (room == 0U) return {0U, 0U, "no context room"};
    const std::uint64_t rows = std::min({tile_rows, room, std::uint64_t{UINT32_MAX}});
    return {static_cast<std::uint32_t>(rows), outputs, rows == tile_rows ? "tile" : "context"};
}

// The tile warm-up has already sized the prompt scratch. A short cohort gives each built slot a pending
// token and leaves two outputs after prefill, enough to enter a speculative verify window.
[[nodiscard]] constexpr StartupWarmupPlan plan_startup_cohort_warmup(bool enabled, std::size_t lanes,
                                                                     std::uint64_t context_tokens) {
    if (lanes < 2U) return {0U, 0U, "one slot"};
    auto plan = plan_startup_warmup(enabled, 32U, context_tokens, 3U);
    plan.lanes = std::min(lanes, std::size_t{8});
    if (plan.reason == "tile") plan.reason = "short prompt";
    return plan;
}

// Deterministic synthetic ids spread over [1, vocabulary / 2): ordinary tokens (the special and control tokens of the
// supported vocabularies sit at the top), varied so a mixture-of-experts router visits many experts.
[[nodiscard]] inline std::vector<std::uint32_t> startup_warmup_prompt(std::uint32_t rows, std::uint64_t vocabulary,
                                                                     std::size_t lane = 0) {
    std::vector<std::uint32_t> ids(rows);
    const std::uint64_t span = std::max<std::uint64_t>(vocabulary / 2U, 2U) - 1U;
    std::uint64_t s = 0x9E3779B97F4A7C15ULL ^ static_cast<std::uint64_t>(lane);
    for (auto& id : ids) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        id = static_cast<std::uint32_t>(1U + (s >> 33U) % span);
    }
    return ids;
}

[[nodiscard]] inline std::string startup_warmup_line(std::string_view who, const StartupWarmupPlan& plan, double ms) {
    std::string out(who);
    out += " warm-up: ";
    if (!plan.rows) return out + "none (" + std::string(plan.reason) + ")";
    if (plan.lanes > 1U) out += std::to_string(plan.lanes) + " lanes, ";
    out += std::to_string(plan.rows) + " rows + " + std::to_string(plan.outputs) +
           (plan.outputs == 1U ? " token (" : " tokens (") + std::string(plan.reason) + ") " +
           std::to_string(static_cast<long long>(ms)) + " ms before listening";
    return out;
}

// Thrown by `run` when the request path finished the warm-up request with an error (its own failure report, the same
// one a client request would get): the only failure the start tolerates.
struct StartupWarmupFailed : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct StartupWarmupResult {
    double ms = 0.0;        // wall milliseconds of the warm-up (0 without one)
    std::string failure{};  // empty: ran to completion; else the failed request's error (the server starts lazily)
};

[[nodiscard]] inline std::string startup_warmup_line(std::string_view who, const StartupWarmupPlan& plan,
                                                     const StartupWarmupResult& result) {
    if (result.failure.empty()) return startup_warmup_line(who, plan, result.ms);
    std::string line = std::string(who) + " warm-up: ";
    if (plan.lanes > 1U) line += std::to_string(plan.lanes) + " lanes, ";
    return line + std::to_string(plan.rows) + " rows + " + std::to_string(plan.outputs) +
           (plan.outputs == 1U ? " token (" : " tokens (") + std::string(plan.reason) + ") FAILED after " +
           std::to_string(static_cast<long long>(result.ms)) + " ms (" + result.failure + "): lazy start";
}

// Runs `run(prompt)` for a planned warm-up (nothing without a plan). `run` drives the engine's request path to
// completion; it throws StartupWarmupFailed when that path reports the request as failed (returned as `failure`, the
// start goes on lazily) and lets any other exception through (an engine fault fails the start).
template <class Run>
StartupWarmupResult run_startup_warmup(const StartupWarmupPlan& plan, std::uint64_t vocabulary, Run&& run) {
    if (!plan.rows) return {};
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&t0] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    try {
        std::forward<Run>(run)(startup_warmup_prompt(plan.rows, vocabulary));
    } catch (const StartupWarmupFailed& failed) {
        return {ms(), failed.what()};
    }
    return {ms(), {}};
}

// Admit every synthetic request before stepping. For a cohort, finish the prompts before
// releasing any decode so that the first target round sees all live lanes.
template <class Admit, class Prefill, class Drain>
StartupWarmupResult run_startup_warmup_round(const StartupWarmupPlan& plan, std::uint64_t vocabulary,
                                            Admit&& admit, Prefill&& prefill, Drain&& drain) {
    return run_startup_warmup(plan, vocabulary, [&](std::vector<std::uint32_t> prompt) {
        struct Completion {
            std::size_t count = 0;
            std::string failure;
        };
        const auto completed = std::make_shared<Completion>();
        const auto finish = [completed](std::string_view error) {
            ++completed->count;
            if (!error.empty() && completed->failure.empty()) completed->failure = error;
        };
        for (std::size_t lane = 0; lane < plan.lanes; ++lane)
            admit(lane == 0U ? std::move(prompt) : startup_warmup_prompt(plan.rows, vocabulary, lane), plan.outputs, finish);
        if (plan.lanes > 1U) prefill();
        drain();
        if (completed->count != plan.lanes || !completed->failure.empty())
            throw StartupWarmupFailed(completed->failure.empty() ? "no completion" : completed->failure);
    });
}

}  // namespace strix::serve
