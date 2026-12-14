#pragma once
// Batched device sampling of the cohort route.
//
// The cohort's sampled rows live in the forward's last step. Row by row, each costs its own gather exchange, stream
// wait, decision call and publish exchange (BatchForward::sample_decode_token). The forward also decides many rows in
// one gather, one decision call over request groups (DeviceSampleGroup) and one publish, as its native step does for
// the rows of its sampled mask (BatchForward::sample_decode_rows). This binding maps the shared cohort's two batched
// requests onto that call:
//  - rows(): the round's one-row lanes (CohortBackend::sample_round). Each id, draw and count equals sample_final.
//  - window(): one lane's verify window (CohortBackend::sample_window), uncounted: the caller keeps the coupled prefix
//    and counts the rows it uses, as the forward's native step leaves the count of its sampled rows to its caller.
// A prompt's final row is a host slice per member, not a resident row: it keeps the one-row path.
//
// Host-only template over the forward and its FinalLogitRows (BatchForward on the device, fakes in the host test).
#include "strix/deepseek41_batch_rows.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/token_sampling.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::deepseek41::serve {

template <class Forward, class Logits>
class CohortSampleBatch {
public:
    // decides: this rank passes the samplers to the forward (rank 0 of a pair; rank 1 joins the gather and the
    // publish and receives the ids).
    CohortSampleBatch(Forward& forward, Logits& logits, bool decides) : forward_(forward), logits_(logits), decides_(decides) {}

    // entries' lane = the score member Logits::sample(member, ...) reads
    void rows(std::span<::strix::serve::CohortSample> samples) {
        if (samples.empty()) return;
        for (const auto& s : samples)
            if (s.sampler == nullptr) throw std::logic_error("DeepSeek cohort samples: a round sample without its sampler");
        if (!logits_.resident()) {
            for (auto& s : samples) s.token = logits_.sample(s.lane, s.position, decides_ ? s.sampler : nullptr);
            return;
        }
        requests_.clear();
        for (const auto& s : samples) requests_.push_back({logits_.row(s.lane), s.position, decides_ ? s.sampler : nullptr});
        tokens_.assign(samples.size(), 0U);
        forward_.sample_decode_rows(std::span<const batch_rows::SampledRow>(requests_), std::span<std::uint32_t>(tokens_), true);
        for (std::size_t i = 0; i < samples.size(); ++i) samples[i].token = tokens_[i];
    }
    // rows [first_row, first_row + picks.size()) of the current step, decided at position, position + 1, ...
    void window(std::uint32_t first_row, TokenSampler& sampler, std::uint64_t position, std::span<std::uint32_t> picks) {
        if (picks.empty()) return;
        if (!logits_.resident()) throw std::logic_error("DeepSeek cohort samples: a sampled window without a resident step");
        requests_.clear();
        for (std::size_t i = 0; i < picks.size(); ++i)
            requests_.push_back({first_row + static_cast<std::uint32_t>(i), position + i, decides_ ? &sampler : nullptr});
        forward_.sample_decode_rows(std::span<const batch_rows::SampledRow>(requests_), picks, false);
    }

private:
    Forward& forward_;
    Logits& logits_;
    bool decides_;
    std::vector<batch_rows::SampledRow> requests_;
    std::vector<std::uint32_t> tokens_;
};

}  // namespace strix::deepseek41::serve
