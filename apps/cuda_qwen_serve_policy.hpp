#pragma once
// CUDA Qwen serving: the session reservation both entry points resolve (ONE RESOLVER). The cohort server's admission and
// the serialized path (--http-slots 1, the CLI-shaped generate()) call request_positions() with the same rule, so a
// request gets the same session capacity either way. Host-only (tests/cuda_qwen_serve_policy_tests.cpp).
#include "strix/serve/engine.hpp"
#include "strix/serve/job_sampling.hpp"
#include "strix/serve/session_reservation.hpp"
#include "strix/token_sampling.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace cuda_qwen_serve {

// The shared request translation (strix/serve/job_sampling.hpp), held by value per request. The host decision below
// reads the final logits row back (4 x vocab bytes) until the shared CUDA device sampler binds here.
inline std::optional<strix::TokenSampler> make_job_sampler(const strix::serve::GenerationJob& job,
    const strix::TokenSamplerOptions& options = {}) {
    auto shared = strix::serve::make_job_sampler(job.sampling, options);
    if (!shared) return std::nullopt;
    return std::optional<strix::TokenSampler>(std::move(*shared));
}

inline std::uint32_t decide_on_host(strix::TokenSampler& sampler, std::span<const float> final_logits,
                                    std::uint64_t absolute_position) {
    return sampler.decide(final_logits, absolute_position, nullptr).token;
}

// Rows one session may write past its last committed position: one verify window of 1 + up to 7 drafts
// (qwen_prefill_driver.cu kMaxStepRows = 8), doubled so a draft chain never meets the capacity before max_tokens ends.
inline constexpr std::uint64_t kSessionSlack = 16;
// Capacities are multiples of 256 positions (8.1 MB of rows): requests of similar size reuse an idle session as is.
inline constexpr std::uint64_t kDefaultGranule = 256;

struct SessionPolicy {
    std::uint64_t max_positions = 0;
    std::uint64_t granule = kDefaultGranule;  // --session-granule / STRIX_QRTX_SESSION_GRANULE
    bool per_request = true;                  // --session-reserve request|max (STRIX_QRTX_SESSION_RESERVE): max = every session at max_positions
};

inline strix::serve::ReservationRule reservation_rule(const SessionPolicy& p) {
    strix::serve::ReservationRule r;
    r.max_positions = p.max_positions;
    r.granule = p.granule ? p.granule : 1U;
    r.slack = kSessionSlack;
    return r;
}

// The capacity of a request's session (prompt tokens, max_tokens). `max` mode: the context cap (the old fixed sizing).
inline std::uint64_t request_positions(const SessionPolicy& p, std::uint64_t prompt, std::uint64_t max_tokens) {
    if (!p.per_request) return p.max_positions;
    return strix::serve::reservation_positions(reservation_rule(p), prompt, max_tokens);
}

// Session 0's capacity at load (the engine builds it before any request): one granule in request mode.
inline std::uint64_t initial_positions(const SessionPolicy& p) {
    if (!p.per_request) return p.max_positions;
    return p.granule < p.max_positions ? (p.granule ? p.granule : 1U) : p.max_positions;
}

inline std::string describe(const SessionPolicy& p) {
    return p.per_request ? "per request (prompt + max_tokens + " + std::to_string(kSessionSlack) + ", granule " + std::to_string(p.granule) +
                               ", cap " + std::to_string(p.max_positions) + ")"
                         : "fixed at max_positions " + std::to_string(p.max_positions);
}

// ContextDraft (prompt/N-gram lookup) stays alive for greedy speculation independent of whether an
// MTP sidecar is attached (--dflash or --no-mtp still benefits from prompt/N-gram copy).
[[nodiscard]] inline constexpr bool should_build_context_draft(
    bool sampled, bool speculation_enabled, bool context_mode_active) noexcept {
    return !sampled && speculation_enabled && context_mode_active;
}

// Keep auto_mtp enabled under --dflash when the user neither passed --no-mtp nor --mtp-depth 0,
// so C >= 2 cohort steps retain MTP fallback alongside lookup.
[[nodiscard]] inline constexpr bool should_enable_auto_mtp(
    bool explicit_no_mtp, std::uint32_t mtp_depth) noexcept {
    return !explicit_no_mtp && mtp_depth != 0U;
}

// Single-owner DFlash-2 decode can safely run while another slot's prefill chunk is in flight on
// the overlap stream, as long as the inflight slot is not the DFlash owner itself.
[[nodiscard]] inline constexpr bool can_step_dflash_lone(
    bool has_dflash, std::size_t live_decode_count, bool lone_is_dflash_owner,
    bool sampled, bool inflight_is_dflash_owner) noexcept {
    return has_dflash && live_decode_count == 1U && lone_is_dflash_owner &&
           !sampled && !inflight_is_dflash_owner;
}

// Effective DFlash block width on CUDA: explicit --dflash-block wins; with the logistic width
// planner / cut active, run up to B8 (capped by native_block and window_capacity) so confident
// bursts get full width while low-certainty prose trims dynamically; without width_cut, fall back
// to the model's static CUDA default (e.g. 6).
[[nodiscard]] inline constexpr std::uint32_t default_dflash_block_rows(
    std::uint32_t native_block, std::uint32_t window_capacity, std::uint32_t model_default_cuda,
    bool width_cut_enabled, std::uint32_t explicit_block = 0U) noexcept {
    const std::uint32_t cap = native_block < window_capacity ? native_block : window_capacity;
    if (explicit_block != 0U) return explicit_block < cap ? explicit_block : cap;
    if (width_cut_enabled) {
        const std::uint32_t b8 = cap < 8U ? cap : 8U;
        return b8;
    }
    if (native_block >= 8U && model_default_cuda >= 2U)
        return model_default_cuda < cap ? model_default_cuda : cap;
    return cap;
}

}  // namespace cuda_qwen_serve
