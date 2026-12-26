#pragma once

#include "strix/deepseek41/dspark/ds41_dspark.hpp"
#include "strix/spec/cost/acceptance_calibration.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/verify/block_proposer.hpp"

#include "strix/levers.hpp"
#include "strix/serve/logit_transform_selection.hpp"
#include <optional>
#include <string_view>

namespace strix::ds41::dspark {

inline bool sampled_enabled() {
    const char* value = ::strix::levers::raw("STRIX_DS41_SAMPLED_DSPARK");
    return !value || std::string_view(value) != "0";
}

// Keep the integer law as the single source for both the draw and residual.
struct SampledDraft {
    Draft draft;
    std::vector<spec::ExactDistribution> q;
    std::vector<spec::DraftFeatures> features;

    static spec::ExactDistribution quantize(const TokenDistribution& law, spec::DraftFeatures& forecast) {
        using Law = spec::ExactDistribution;
        std::vector<Law::Entry> entries;
        double cumulative = 0, entropy = 0, peak = 0;
        unsigned previous = 0;
        for (std::size_t i = 0; i < law.tokens().size(); ++i) {
            cumulative += law.probabilities()[i];
            const unsigned end = i + 1 == law.tokens().size() ? Law::denominator :
                static_cast<unsigned>(std::min(1., cumulative) * Law::denominator + .5);
            if (end == previous) continue;
            entries.push_back({law.tokens()[i], end - previous});
            const double p = double(end - previous) / Law::denominator;
            peak = std::max(peak, p);
            entropy -= p * std::log(p);
            previous = end;
        }
        std::sort(entries.begin(), entries.end(), [](auto a, auto b) { return a.token_id < b.token_id; });
        forecast = {peak, std::min(1., entropy / std::log(double(vocab)))};
        return Law(std::move(entries));
    }

    void append(spec::ExactDistribution law, spec::DraftFeatures forecast, double uniform) {
        using Law = spec::ExactDistribution;
        q.push_back(std::move(law));
        features.push_back(forecast);
        auto ticket = static_cast<unsigned>(uniform * Law::denominator);
        for (auto [id, mass] : q.back().support()) {
            if (ticket < mass) {
                draft.tokens.at(q.size()) = id;
                return;
            }
            ticket -= mass;
        }
        throw std::invalid_argument("invalid DSpark proposal uniform");
    }

    TokenDraft proposal(std::size_t i, std::uint64_t position, unsigned token) const {
        std::vector<unsigned> ids;
        std::vector<double> probabilities;
        if (i < q.size()) {
            for (auto [id, mass] : q[i].support()) {
                ids.push_back(id);
                probabilities.push_back(double(mass) / spec::ExactDistribution::denominator);
            }
        } else {
            ids.push_back(token);
            probabilities.push_back(1.);
        }
        return {position, token, make_token_distribution_from_probabilities(ids, probabilities), {}};
    }
};

// One chat owns its domain observations. Price the next row before drawing it.
struct SampledWindow {
    spec::AcceptanceCalibration calibration;
    std::optional<spec::DualSam> suffix;
    SampledDraft chain;
    double survival = 1., expected = 1.;

    SampledWindow(std::span<const unsigned> prompt, unsigned anchor) {
        const auto* tail = ::strix::levers::raw("STRIX_DS41_DSPARK_SUFFIX");
        if (tail && std::string_view(tail) == "1") {
            suffix.emplace(prompt);
            suffix->append(anchor);
        }
    }

    std::array<double, 11> costs{};

    template<class Controller>
    void reset(const Controller& controller, unsigned room) {
        for (unsigned r = 1; r <= std::min(10U, room); ++r)
            costs[r] = controller.verify_cost(r) + controller.costs().draft;
        chain = {};
        survival = expected = 1.;
    }

    bool admit(double temperature, spec::DraftFeatures features, bool fixed) {
        const auto i = chain.q.size();
        const auto gain = survival * calibration.predict(temperature, i, features);
        if (!fixed && i && costs[i + 1] > 0 && gain * costs[i + 1] <= expected * (costs[i + 2] - costs[i + 1]))
            return false;
        survival = gain;
        expected += gain;
        return true;
    }

    template<class Drafter, class Request, class Times>
    unsigned generate(Drafter& device, Request& request, unsigned anchor, std::uint64_t position,
                      unsigned room, unsigned fixed, Times* times) {
        auto& sampler = request.target;
        const bool penalize = sampler.policy().temperature > 0 && request.penalties && request.penalties->active();
        std::vector<penalty_detail::Counts> staged;
        std::vector<float> dense, compact;
        if (penalize) {
            staged.reserve(block_size);
            dense.resize(vocab);
        }
        chain.draft.tokens[0] = anchor;
        const auto limit = std::min({room, block_size, fixed ? fixed : block_size});
        device.sample_markov(anchor, limit, times, [&](auto scores, auto ids) {
            spec::DraftFeatures forecast;
            std::span<const float> row = scores;
            if (penalize) {
                // DSpark columns are a subset in drafter order. Transform in target ID space.
                if (scores.size() != ids.size()) throw std::logic_error("DSpark draft logits shape");
                std::fill(dense.begin(), dense.end(), 0.F);
                for (std::size_t i = 0; i < ids.size(); ++i) dense.at(ids[i]) = scores[i];
                ::strix::serve::apply_indexed_logit_transform(dense, request.plan, {}, request.reply, staged);
                compact.resize(ids.size());
                for (std::size_t i = 0; i < ids.size(); ++i) compact[i] = dense[ids[i]];
                row = compact;
            }
            auto law = SampledDraft::quantize(make_token_distribution(row, ids, sampler.policy()), forecast);
            if (!admit(sampler.policy().temperature, forecast, fixed != 0)) return vocab;
            chain.append(std::move(law), forecast, sampler.draft_uniform(position + chain.q.size() + 1));
            sampler.count_draft();
            const auto token = chain.draft.tokens[chain.q.size()];
            if (penalize) {
                const auto it = std::find_if(staged.begin(), staged.end(),
                                             [token](auto entry) { return entry.first == token; });
                if (it == staged.end()) staged.emplace_back(token, 1U);
                else ++it->second;
            }
            return token;
        });
        return static_cast<unsigned>(chain.q.size());
    }

    void extend(std::vector<unsigned>& rows, unsigned room) const {
        if (!suffix || chain.q.empty()) return;
        std::vector<unsigned> ids(rows.begin() + 1, rows.end());
        if (spec::append_suffix_tail(*suffix, ids, {costs, survival, expected, 1., std::min(room, 10U), 8, 80})) {
            rows.resize(1);
            rows.insert(rows.end(), ids.begin(), ids.end());
        }
    }

    template<class Request>
    unsigned verify(Request& request, std::span<const float> logits, std::span<const unsigned> rows,
                    std::uint64_t position, unsigned& after) {
        if (logits.size() != rows.size() * vocab) throw std::logic_error("DSpark verify logits shape");
        unsigned accepted = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto at = position + i + 1;
            std::optional<TokenDraft> proposal;
            if (i + 1 < rows.size()) proposal = chain.proposal(i, at, rows[i + 1]);
            auto row = logits.subspan(i * vocab, vocab);
            std::vector<float> adjusted;
            const bool penalize = request.penalties && request.penalties->active();
            if (penalize) {
                adjusted.assign(row.begin(), row.end());
                ::strix::serve::apply_indexed_logit_transform(adjusted, request.plan, {}, request.reply);
                row = adjusted;
            }
            const auto decision = request.target.decide(row, at, proposal ? &*proposal : nullptr);
            after = decision.token;
            if (penalize) ++request.reply[after];
            if (suffix) suffix->append(after);
            if (!decision.accepted) break;
            ++accepted;
        }
        calibration.observe(request.policy().temperature, chain.features,
                            std::min<std::size_t>(accepted, chain.features.size()));
        return accepted;
    }
};

} // namespace strix::ds41::dspark
