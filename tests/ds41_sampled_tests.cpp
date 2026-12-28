#include "strix/deepseek41/dspark/ds41_sampled.hpp"

namespace {
struct Request {
    strix::TokenSampler target{strix::TokenSamplingPolicy{1.F, 1U}};
    std::optional<strix::TokenPenalties> penalties;
    strix::TokenPenaltyPlan plan;
    strix::TokenCounts reply;
};

struct Drafter {
    template<class Select>
    void sample_markov(unsigned, unsigned depth, int*, Select select) {
        const std::array<float, 3> scores{6.F, 4.F, 2.75F};
        const std::array<unsigned, 3> ids{99, 17, 8};
        for (unsigned i = 0; i < depth; ++i) select(std::span(scores), std::span(ids));
    }
};
}

int main() {
    const std::array<unsigned, 1> prompt{99};
    Request request;
    Drafter device;
    for (bool active : {false, true}) {
        if (active) {
            request.penalties = strix::TokenPenalties{.5, .5, 2.};
            request.plan = strix::TokenPenaltyPlan(*request.penalties, prompt);
            request.reply[99] = 1;
        }
        const auto before = request.reply;
        strix::ds41::dspark::SampledWindow window(prompt, 99);
        if (window.generate(device, request, 99, 1, 2, 2, static_cast<int*>(nullptr)) != 2) return 1;
        if (request.reply != before) return 2;
        if (window.chain.draft.tokens[1] != (active ? 17U : 99U)) return 3;
        if (window.chain.draft.tokens[2] != (active ? 8U : 99U)) return 4;
    }

    // With no truncation, compare every integer mass against hand-adjusted logits.
    Request full{strix::TokenSampler(strix::TokenSamplingPolicy{1.F}), request.penalties,
                 request.plan, {{99, 2}}};
    strix::ds41::dspark::SampledWindow window(prompt, 99);
    window.generate(device, full, 99, 1, 1, 1, static_cast<int*>(nullptr));
    const std::array<float, 3> expected{1.5F, 4.F, 2.75F};
    const std::array<unsigned, 3> ids{99, 17, 8};
    strix::spec::DraftFeatures forecast;
    const auto law = strix::ds41::dspark::SampledDraft::quantize(
        strix::make_token_distribution(expected, ids, full.target.policy()), forecast);
    for (auto id : ids)
        if (window.chain.q.front().mass(id) != law.mass(id)) return 5;
}
