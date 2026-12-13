#include "strix/head_argmax.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/device_sampled_windows.hpp"
#include "strix/serve/job_sampling.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace strix::serve;

int failures = 0;
void check(bool ok, std::string_view message) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

std::array<float, 5> final_row(std::uint32_t fed, std::uint64_t position) {
    std::array<float, 5> logits{0.9F, 0.85F, 0.95F, 0.91F, 0.87F};
    logits[(fed + position) % logits.size()] = 1.0F;
    return logits;
}

class FakeBackend final : public CohortBackend {
public:
    explicit FakeBackend(bool sampling = true, std::uint32_t count = 3, bool exact = false)
        : sampling_(sampling), count_(count), exact_(exact) {}

    std::uint32_t lanes() const override { return count_; }
    std::uint32_t rows_per_forward() const override { return std::max(count_, 12U); }
    std::uint32_t max_positions() const override { return 512; }
    bool supports_final_logits() const override { return sampling_; }

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (first) {
            positions_.at(lane) = 0;
            markers_.at(lane) = tokens.front();
            committed.at(lane).clear();
        }
        positions_.at(lane) += tokens.size();
    }

    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(pending_.empty(), "verify starts outside a pending window");
        pending_.assign(groups.begin(), groups.end());
        pending_ids_.assign(tokens.begin(), tokens.end());
        peak_lanes = std::max(peak_lanes, groups.size());
        std::size_t base = 0;
        bool greedy = false, sampled = false;
        for (const auto& g : groups) {
            const auto lane = g.lane;
            // the driver names exactly the rows whose final logits a sampled lane will read
            if (g.reads_scores != (markers_.at(lane) == 2U)) ++score_flag_errors;
            if (markers_.at(lane) == 2U) {
                sampled = true;
                check(g.rows == 1U, "sampled lane never verifies a context draft");
            } else {
                greedy = true;
            }
            for (std::size_t i = 0; i < g.rows; ++i) top[base + i] = tokens[base + i];
            const auto last = base + g.rows - 1U;
            logits_.at(lane) = final_row(tokens[last], positions_.at(lane) + g.rows);
            base += g.rows;
        }
        mixed_window = mixed_window || (greedy && sampled);
    }

    std::span<const float> read_final_logits(std::uint32_t lane) override {
        check(!pending_.empty() && markers_.at(lane) == 2U, "only sampled lanes read pending logits");
        ++reads;
        return logits_.at(lane);
    }

    bool samples_policy_on_device(const strix::TokenSamplingPolicy& policy) const override {
        return exact_ && resident_device_single_support(policy);
    }
    bool samples_in_round() const override { return exact_; }
    void sample_round(std::span<CohortSample> samples) override {
        peak_samples = std::max(peak_samples, samples.size());
        CohortBackend::sample_round(samples);
    }
    std::uint32_t sample_final(std::uint32_t lane, strix::TokenSampler& sampler, std::uint64_t position) override {
        (void)sampler.uniforms(position, false);
        const auto token = strix::head_argmax::reference(logits_.at(lane)).index;
        sampler.count(strix::TokenDecision{token});
        return token;
    }

    void commit(std::span<const std::uint32_t> accept) override {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < accept.size(); ++i) {
            const auto& group = pending_.at(i);
            positions_.at(group.lane) += accept[i];
            const auto kept = std::span<const std::uint32_t>(pending_ids_).subspan(offset, accept[i]);
            committed.at(group.lane).insert(committed.at(group.lane).end(), kept.begin(), kept.end());
            offset += group.rows;
        }
        pending_.clear();
    }

    void release(std::uint32_t) override {}

    std::size_t peak_lanes = 0, peak_samples = 0;
    std::array<std::vector<std::uint32_t>, 16> committed;
    unsigned reads = 0;
    unsigned score_flag_errors = 0;
    bool mixed_window = false;

private:
    bool sampling_;
    std::uint32_t count_;
    bool exact_;
    std::array<std::uint64_t, 16> positions_{};
    std::array<std::uint32_t, 16> markers_{};
    std::array<std::array<float, 5>, 16> logits_{};
    std::vector<CohortGroup> pending_;
    std::vector<std::uint32_t> pending_ids_;
};

std::map<std::uint64_t, CohortResult> run(FakeBackend& backend, const std::vector<CohortRequest>& requests) {
    CohortConfig config;
    config.prior = {10.0, 0.01, 0.0, 0.0};
    config.learn_cost = false;
    CohortDecoder decoder(backend, config);
    decoder.set_fake_clock(0.01);
    for (const auto& request : requests) decoder.submit(request);
    decoder.run();
    std::map<std::uint64_t, CohortResult> results;
    for (auto& result : decoder.take_finished()) results.emplace(result.id, std::move(result));
    return results;
}

std::vector<std::uint32_t> reference(const CohortRequest& request) {
    strix::TokenSampler sampler(request.sampling, request.sampler_options);
    auto token = request.prompt.back();
    std::vector<std::uint32_t> ids;
    for (std::uint64_t i = 0; i < request.max_tokens; ++i) {
        const auto position = request.prompt.size() + i;
        token = sampler.decide(final_row(token, position), position, nullptr).token;
        ids.push_back(token);
    }
    return ids;
}
}  // namespace

int main() {
    using strix::profile::Name;
    check(!resident_device_cdf_candidate(Name::standard) && !device_sampled_windows_candidate(Name::standard),
          "the experimental device CDF stays off in EXACT");
    // Sampled window admission. Explicit switches keep their meaning; unset admits coupled windows only where the
    // one-row sampled turns of the backend already use the device CDF, and never under EXACT.
    using strix::serve::resolve_sampled_windows;
    using Mode = strix::serve::SampledWindowMode;
    constexpr std::optional<bool> unset, on = true, off = false;
    static_assert(resolve_sampled_windows(Name::fast, true, unset, unset).mode == Mode::coupled);
    static_assert(resolve_sampled_windows(Name::turbo, false, unset, unset).mode == Mode::off);
    static_assert(resolve_sampled_windows(Name::standard, true, on, on).mode == Mode::off);
    for (const bool rows_on_device : {false, true})
        for (const auto windows : {unset, on, off})
            for (const auto rows : {unset, on, off})
                check(!resolve_sampled_windows(Name::standard, rows_on_device, windows, rows).enabled(),
                      "no device window under EXACT");
    for (const auto tier : {Name::fast, Name::turbo}) {
        const auto host_rows = resolve_sampled_windows(tier, false, unset, unset);
        check(!host_rows.enabled() && std::string_view(host_rows.reason) == "host-row-cdf-gate-pending",
              "a host row CDF keeps device windows opt-in until their gate has run");
        const auto device_rows = resolve_sampled_windows(tier, true, unset, unset);
        check(device_rows.mode == Mode::coupled && !device_rows.rejection() &&
              std::string_view(device_rows.reason) == "device-row-cdf",
              "a device row CDF admits coupled windows and no rejection window");
        for (const bool rows_on_device : {false, true}) {
            check(resolve_sampled_windows(tier, rows_on_device, on, unset).mode == Mode::all &&
                  resolve_sampled_windows(tier, rows_on_device, on, off).mode == Mode::all,
                  "the window opt-in admits every window");
            check(!resolve_sampled_windows(tier, rows_on_device, off, unset).enabled() &&
                  !resolve_sampled_windows(tier, rows_on_device, off, on).enabled(), "the window switch turns windows off");
            check(resolve_sampled_windows(tier, rows_on_device, unset, on).mode == Mode::all,
                  "the row opt-in still enables windows");
            check(!resolve_sampled_windows(tier, rows_on_device, unset, off).enabled(),
                  "an explicit host row CDF declines windows");
        }
        // With host rows the admission is the legacy candidate (the GLM binding still reads it).
        check(strix::serve::sampled_windows_admission(tier, false).enabled() == device_sampled_windows_candidate(tier),
              "admission matches the legacy candidate on a host row CDF");
    }
    if (strix::env_flag_default_off("STRIX_SERVE_DEVICE_SAMPLED_WINDOWS", strix::EnvFlagMatch::first_character)) {
        const auto rows = strix::env_flag_default_on("STRIX_SERVE_DEVICE_SAMPLING", strix::EnvFlagMatch::first_character);
        for (auto tier : {Name::fast, Name::turbo}) {
            check(device_sampled_windows_candidate(tier), "the opt-in enables device windows");
            check(resident_device_cdf_candidate(tier) == rows, "the native row CDF honors its explicit override");
        }
    }

    const std::array<float, 5U> tied{-1.0F, -0.0F, 0.0F, -1.0F, -2.0F};
    const strix::TokenSamplingPolicy single_support{0.6F, 1U, 0.9F, 0.1F, 93U};
    strix::TokenSampler single(single_support);
    const auto exact_id = strix::head_argmax::reference(tied).index;
    for (std::uint64_t pos = 0U; pos < 64U; ++pos)
        check(single.decide(tied, pos, nullptr).token == exact_id && exact_id == 1U,
              "top-k 1 is the same finite first maximum for every draw, including signed zeros");
    check(resident_device_single_support(single_support) ==
              (strix::device_token_sampling_enabled(single_support) && strix::envcfg::flag("STRIX_SERVE_EXACT_SAMPLING", true)),
          "single-support device admission honors the exact and host off switches");

    const CohortRequest greedy{1, std::vector<std::uint32_t>(32, 1), 64, {}};
    auto zero = greedy;
    zero.sampling = {0.0F, 3U, 0.875F, 0.125F, 51U};
    const CohortRequest sampled{2, std::vector<std::uint32_t>(32, 2), 64, {}, {0.75F, 4U, 0.875F, 0.125F, 51U}};
    const CohortRequest other_seed{3, sampled.prompt, sampled.max_tokens, {}, {0.75F, 4U, 0.875F, 0.125F, 91U}};

    FakeBackend greedy_backend(false);
    const auto old = run(greedy_backend, {greedy}).at(greedy.id);
    const auto temp_zero = run(greedy_backend, {zero}).at(zero.id);
    check(old.ids == std::vector<std::uint32_t>(64, 1U) && temp_zero.ids == old.ids,
          "temperature zero produces the existing greedy ids");
    check(old.drafted > 0U && temp_zero.drafted == old.drafted && temp_zero.accepted == old.accepted &&
          temp_zero.steps == old.steps && greedy_backend.reads == 0U && temp_zero.sampling == "greedy",
          "temperature zero preserves greedy draft scheduling and device picks");
    const auto refused = run(greedy_backend, {sampled}).at(sampled.id);
    check(refused.ids.empty() && refused.error.starts_with("temperature"), "backend without readback refuses sampling");

    FakeBackend mixed, reordered, solo;
    const auto first = run(mixed, {zero, sampled, other_seed});
    const auto second = run(reordered, {other_seed, sampled, zero});
    const auto alone = run(solo, {sampled}).at(sampled.id);
    check(mixed.mixed_window && reordered.mixed_window, "both lane orders exercise greedy and sampled rows together");
    check(first.at(greedy.id).ids == old.ids && second.at(greedy.id).ids == old.ids,
          "sampled neighbors preserve greedy ids");
    for (const auto* request : {&sampled, &other_seed}) {
        const auto& a = first.at(request->id);
        const auto& b = second.at(request->id);
        check(a.error.empty() && a.ids == b.ids && a.ids == reference(*request),
              "lane order does not affect decisions from the final row and absolute position");
        check(a.drafted == 0U && b.drafted == 0U && a.accepted == 0U && b.accepted == 0U &&
              a.sampling == "sampling-v1" && b.sampling == "sampling-v1", "sampled receipts report no drafts");
    }
    check(alone.ids == first.at(sampled.id).ids && alone.ids != first.at(other_seed.id).ids,
          "same seed replays solo, different seeds differ");
    check(mixed.reads == 128U && reordered.reads == 128U && solo.reads == 64U, "one readback per sampled decision");
    check(greedy_backend.score_flag_errors == 0U && mixed.score_flag_errors == 0U && reordered.score_flag_errors == 0U &&
              solo.score_flag_errors == 0U, "verify groups flag exactly the lanes that read their final logits");
    auto focal = sampled;
    focal.sampler_options.trace_rng = true;
    FakeBackend baseline(true, 1);
    auto exact = focal;
    exact.sampling.top_k = 1U;
    auto exact_peer = exact;
    exact_peer.id = 4U;
    FakeBackend exact_batch(true, 3U, true);
    const auto exact_results = run(exact_batch, {exact, exact_peer, other_seed});
    check(exact_results.at(exact.id).ids == reference(exact) &&
              exact_results.at(exact_peer.id).ids == reference(exact_peer) &&
              exact_results.at(other_seed.id).ids == reference(other_seed),
          "policy-limited device rounds preserve sampled IDs and leave other policies on the host");
    if (resident_device_single_support(exact.sampling))
        check(exact_batch.peak_samples == 2U && exact_batch.reads == other_seed.max_tokens,
              "only the two eligible samples share the device round");

    const auto one = run(baseline, {focal}).at(focal.id);
    const auto expected = reference(focal);
    check(one.ids == expected && one.sampling_receipt.find("\"rng_digest\":") != std::string::npos,
          "C1 records the seeded target draws");
    std::vector<std::uint32_t> expected_commit{focal.prompt.back()};
    expected_commit.insert(expected_commit.end(), expected.begin(), expected.end() - 1);
    check(baseline.committed[0] == expected_commit, "C1 committed the expected input IDs");

    for (const std::uint32_t width : {8U, 16U}) {
        FakeBackend backend(true, width);
        std::vector<CohortRequest> requests;
        for (std::uint32_t i = 0; i + 1 < width; ++i) {
            auto filler = sampled;
            filler.id = 100U + i;
            filler.sampling.seed = 500U + i;
            requests.push_back(std::move(filler));
        }
        requests.push_back(focal);
        const auto results = run(backend, requests);
        const auto& result = results.at(focal.id);
        check(backend.peak_lanes == width, "the backend performed a full-width verify");
        check(result.error.empty() && result.ids == one.ids && result.sampling_receipt == one.sampling_receipt,
              "C8 and C16 preserve C1 sample IDs and RNG digest after changing slots");
        check(backend.committed.at(width - 1) == expected_commit, "C8 and C16 preserve the C1 backend commits");
    }
    return failures == 0 ? 0 : 1;
}
