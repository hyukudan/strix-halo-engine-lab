#pragma once

#include "strix/env_flags.hpp"
#include "strix/core/profile_name.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/token_sampling_device.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// A device CDF can move a boundary relative to the host CDF. The window
// opt-in also enables the row CDF unless the row switch explicitly disables it.
[[nodiscard]] inline bool resident_device_cdf_candidate(profile::Name tier) {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
        envcfg::flag("STRIX_SERVE_DEVICE_SAMPLING",
                     env_flag_default_off("STRIX_SERVE_DEVICE_SAMPLED_WINDOWS", EnvFlagMatch::first_character));
}

// Which sampled speculative windows a resident decoder decides on the device.
//   off:     none. A sampled lane of a shared round holds one row and takes no draft.
//   coupled: windows of coupled samplers. Each row is decided as without a draft, by the row kernels that decide the
//            lane's one-row turns, with the same uniforms: drafts change the rows per turn, not the sampled tokens.
//   all:     also rejection windows. The realised stream of a seed differs from the one-row stream.
enum class SampledWindowMode : std::uint8_t { off, coupled, all };
struct SampledWindowAdmission {
    SampledWindowMode mode = SampledWindowMode::off;
    const char* reason = "exact-host-cdf";
    [[nodiscard]] constexpr bool enabled() const noexcept { return mode != SampledWindowMode::off; }
    [[nodiscard]] constexpr bool rejection() const noexcept { return mode == SampledWindowMode::all; }
    [[nodiscard]] constexpr const char* name() const noexcept {
        return mode == SampledWindowMode::all ? "all" : mode == SampledWindowMode::coupled ? "coupled" : "off";
    }
};

// `windows` and `rows` are the explicit values of STRIX_SERVE_DEVICE_SAMPLED_WINDOWS and STRIX_SERVE_DEVICE_SAMPLING
// (unset: no value). `device_row_cdf`: the backend already decides one-row sampled turns with the device CDF in this
// tier (HIP), so a device window adds no sampling arithmetic. Where rows use the host CDF (CUDA), the device window
// moves the CDF from the host to the device: that stays an explicit FAST/TURBO opt-in until its gate has run.
[[nodiscard]] constexpr SampledWindowAdmission resolve_sampled_windows(profile::Name tier, bool device_row_cdf,
    std::optional<bool> windows, std::optional<bool> rows) noexcept {
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return {SampledWindowMode::off, "exact-host-cdf"};
    if (windows) return *windows ? SampledWindowAdmission{SampledWindowMode::all, "explicit"}
                                 : SampledWindowAdmission{SampledWindowMode::off, "explicit-off"};
    if (rows) return *rows ? SampledWindowAdmission{SampledWindowMode::all, "explicit-row-cdf"}
                           : SampledWindowAdmission{SampledWindowMode::off, "row-cdf-off"};
    if (!device_row_cdf) return {SampledWindowMode::off, "host-row-cdf-gate-pending"};
    return {SampledWindowMode::coupled, "device-row-cdf"};
}

// Byte 0 decides, as the two switches always read: '1' on, '0' off, anything else unset.
[[nodiscard]] inline std::optional<bool> sampled_window_switch(const char* name) {
    const char* raw = envcfg::lookup_unrecorded(name);
    if (raw && raw[0] == '1') return true;
    if (raw && raw[0] == '0') return false;
    return std::nullopt;
}

[[nodiscard]] inline SampledWindowAdmission sampled_windows_admission(profile::Name tier, bool device_row_cdf) {
    return resolve_sampled_windows(tier, device_row_cdf, sampled_window_switch("STRIX_SERVE_DEVICE_SAMPLED_WINDOWS"),
                                   sampled_window_switch("STRIX_SERVE_DEVICE_SAMPLING"));
}

[[nodiscard]] inline bool device_sampled_windows_candidate(profile::Name tier) {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
        envcfg::flag("STRIX_SERVE_DEVICE_SAMPLED_WINDOWS", resident_device_cdf_candidate(tier));
}

[[nodiscard]] inline bool resident_device_exact_sampling_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_EXACT_SAMPLING", true);
    return enabled;
}

// With one retained token, the host CDF always returns the first maximum.
[[nodiscard]] inline bool resident_device_single_support(const TokenSamplingPolicy& policy) {
    return resident_device_exact_sampling_enabled() && token_sampling_enabled(policy) &&
        policy.top_k == 1U && device_token_sampling_enabled(policy);
}

// The engine supplies the first device score row of each physical window.
// A null score row, or a request that needs the host sampler, keeps its old path.
template <class GetSampler, class ScoreRows>
void sample_device_windows(GetSampler get_sampler, std::span<CohortSampleWindow> requests,
    ScoreRows score_rows, std::size_t pitch, std::uint32_t vocabulary, bool allow_rejection, void* stream) {
    std::vector<std::size_t> indices;
    std::vector<const float*> scores;
    std::size_t total = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        auto& w = requests[i];
        w.result = {};
        const auto rows = w.drafts.size() + 1U;
        if (!w.sampler || !device_token_sampling_enabled(w.sampler->policy()) || w.sampler->rng_digest() ||
            w.sampler->options().force_reject_row != TokenSamplerOptions::forced_rejection_off ||
            (!allow_rejection && rows > 1U && !w.sampler->coupled()) || rows > spec::sampled_window_max_rows ||
            w.stop.size() > spec::sampled_window_max_stops || rows > spec::sampled_window_batch_max_rows - total ||
            std::ranges::any_of(w.drafts, [vocabulary](auto token) { return token >= vocabulary; }))
            continue;
        const auto* logits = score_rows(w.lane, rows);
        if (!logits) continue;
        indices.push_back(i);
        scores.push_back(logits);
        total += rows;
    }
    if (indices.empty()) return;

    std::vector<DeviceSampleRow> score(total);
    std::vector<TokenDraft> proposals(total - indices.size());
    std::vector<DeviceSampleWindow> windows;
    windows.reserve(indices.size());
    std::size_t base = 0, proposal = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto& w = requests[indices[i]];
        const auto count = w.drafts.size() + 1U;
        auto rows = std::span(score).subspan(base, count);
        for (std::size_t row = 0; row < count; ++row) {
            const auto* logits = scores[i] + row * pitch;
            const auto position = w.position + row;
            auto& out = rows[row];
            out = {{{}, reinterpret_cast<std::uintptr_t>(logits), sizeof(float) * std::uint64_t{vocabulary}, 0U}, position};
            if (row < w.drafts.size()) {
                auto& draft = proposals[proposal++];
                draft.position = position;
                draft.token = w.drafts[row];
                out.draft = &draft;
            }
        }
        windows.push_back({{w.sampler, rows}, w.stop});
        base += count;
    }
    std::vector<spec::SampledWindowResult> results(windows.size());
    get_sampler().decide_windows(windows, results, stream);
    for (std::size_t i = 0; i < indices.size(); ++i) requests[indices[i]].result = results[i];
}

// One serial owner per device workspace. Allocate only when a request uses
// the device path, and address windows in the caller's physical score layout.
template <class Sampler>
class DeviceWindowSampler {
public:
    [[nodiscard]] Sampler& device(std::uint32_t vocabulary, std::uint32_t max_rows) {
        if (!sampler_) sampler_ = std::make_unique<Sampler>(vocabulary, max_rows);
        return *sampler_;
    }

    template <class Error = std::invalid_argument, class ScoreRow>
    void sample(std::span<CohortSampleWindow> requests, std::uint32_t score_count, ScoreRow score_row,
                std::size_t pitch, std::uint32_t vocabulary, std::uint32_t max_rows, bool allow_rejection,
                void* stream, const char* invalid_window) {
        sample_device_windows([&]() -> Sampler& { return device(vocabulary, max_rows); }, requests,
            [&](std::uint32_t row, std::size_t count) {
                if (row >= score_count || count > score_count - row) throw Error(invalid_window);
                return score_row(row);
            }, pitch, vocabulary, allow_rejection, stream);
    }

private:
    std::unique_ptr<Sampler> sampler_;
};

}  // namespace strix::serve
