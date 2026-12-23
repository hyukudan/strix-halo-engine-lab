#pragma once
#include "strix/serve/engine.hpp"
#include "strix/spec/window_rate.hpp"
#include "strix/spec/verify/predictable_depth.hpp"
#include "strix/spec/verify/device_window_accept.hpp"
#include "strix/token_sampling.hpp"
#include <array>
#include <optional>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <vector>
#include "strix/dist/transport.hpp"

namespace strix::dist { class DeviceExchange; }
namespace strix::models::muse_glimmer {
// Both the packed shortlist and the target head bind to the same 24-bit
// law. Round cumulative boundaries so the final mass is exactly one.
inline spec::ExactDistribution head_law(std::span<const float> scores,std::span<const unsigned> ids,
                                         const TokenSamplingPolicy& policy) {
    const auto dist=make_token_distribution(scores,ids,policy);
    using Law=spec::ExactDistribution;
    std::vector<Law::Entry> entries;
    double cumulative=0;
    unsigned previous=0;
    for (std::size_t i=0;i<dist.tokens().size();++i) {
        cumulative+=dist.probabilities()[i];
        const unsigned end=i+1==dist.tokens().size()?Law::denominator:
            static_cast<unsigned>(std::round(std::min(1.,cumulative)*Law::denominator));
        if (end>previous) entries.push_back({dist.tokens()[i],end-previous});
        previous=end;
    }
    std::ranges::sort(entries,{},&Law::Entry::token_id);
    return Law(std::move(entries));
}

// One complete round price per target width, including the anchor.
// Without a measured table use relative weight passes for the packed
// projections. The five assistant layers always process the full block.
inline constexpr unsigned kMaxDraftBlock = 32U;
using WindowPrices=std::array<double,kMaxDraftBlock+1>;

// Keep savings from productive rounds across a streak of rejections.
// Two empty initial rounds still bound the cost on unpredictable input.
struct DraftBudget {
    double excess_ms = 0;
    unsigned rounds = 0;
    bool accepted = false;

    bool retire(const WindowPrices& prices, unsigned rows, unsigned kept, unsigned max_block = 16U) {
        ++rounds;
        accepted |= kept>1;
        excess_ms+=prices[rows]-kept*prices[1];
        const unsigned cap_idx = std::min(max_block, kMaxDraftBlock);
        return rounds>=2 && (!accepted || excess_ms>=prices[cap_idx]);
    }
};

inline WindowPrices read_window_prices(const std::filesystem::path& path) {
    std::ifstream in(path);
    WindowPrices prices{};
    unsigned count = 0;
    double value = 0;
    while (in >> value) {
        if (count >= kMaxDraftBlock || !(value > 0 && std::isfinite(value)))
            throw std::invalid_argument("--window-ms expects 16..32 positive complete round times");
        prices[++count] = value;
    }
    if (count < 16U || !in.eof())
        throw std::invalid_argument("--window-ms expects 16..32 positive complete round times");
    const double slope = std::max(0.0, prices[count] - prices[count - 1U]);
    for (unsigned r = count + 1U; r <= kMaxDraftBlock; ++r)
        prices[r] = prices[count] + slope * static_cast<double>(r - count);
    return prices;
}

inline WindowPrices packed_prices() {
    WindowPrices prices{};
    for (unsigned r=1;r<=kMaxDraftBlock;++r)
        prices[r]=r/4+r%4+4.*5./52.;
    return prices;
}

struct PackedSelector {
    std::array<unsigned,(kMaxDraftBlock-1)*16> ids{};
    std::array<float,(kMaxDraftBlock-1)*16*16> edges{};

    // The modal predecessor is a forecast only. The sampled law below
    // always uses the actual draw at the preceding position.
    void forecast(std::span<spec::DraftFeatures> rows,TokenSamplingPolicy policy) const {
        if (rows.size()>kMaxDraftBlock-1) throw std::invalid_argument("Muse selector forecast depth");
        if (policy.temperature==0) policy.temperature=1;
        unsigned prev=0;
        for (std::size_t j=0;j<rows.size();++j) {
            const auto scores=std::span(edges).subspan((j*16+prev)*16,16);
            const auto dist=make_token_distribution(scores,{},policy);
            double peak=0,entropy=0;
            for (double p:dist.probabilities()) {
                peak=std::max(peak,p);
                if (p>0) entropy-=p*std::log(p);
            }
            rows[j]={std::min(1.,peak),std::clamp(entropy/std::log(16.),0.,1.)};
            prev=static_cast<unsigned>(std::ranges::max_element(scores)-scores.begin());
        }
    }

    spec::BlockProposal propose(unsigned first,unsigned neural,const TokenSamplingPolicy& policy,
                                spec::ExactCounter choose) const {
        if (neural>kMaxDraftBlock-1) throw std::invalid_argument("Muse selector proposal depth");
        auto law=[&](std::span<const unsigned> prefix) {
            const auto j=prefix.size();
            auto candidates=std::span(this->ids).subspan(j*16,16);
            std::size_t prev=0;
            if (j) {
                auto prior=std::span(this->ids).subspan((j-1)*16,16);
                prev=static_cast<std::size_t>(std::ranges::find(prior,prefix.back())-prior.begin());
                if (prev==16) throw std::logic_error("Muse predecessor missing");
            }
            auto scores=std::span(edges).subspan((j*16+prev)*16,16);
            if (policy.temperature==0) return spec::ExactDistribution(candidates[static_cast<std::size_t>(std::ranges::max_element(scores)-scores.begin())]);
            return head_law(scores,candidates,policy);
        };
        return spec::PredictableDepthPolicy(neural).propose(first,law,choose);
    }
};

inline unsigned select_bonus(const spec::ExactDistribution& law,std::uint64_t key,unsigned position,bool enabled) {
    std::vector<unsigned> tokens;
    std::vector<double> probabilities;
    tokens.reserve(law.support().size());
    probabilities.reserve(law.support().size());
    for (auto [id,mass]:law.support()) {
        tokens.push_back(id);
        probabilities.push_back(double(mass)/spec::ExactDistribution::denominator);
    }
    const spec::PreparedBonusRow row{tokens.data(),probabilities.data(),static_cast<unsigned>(tokens.size()),0};
    const spec::BonusPolicy policy{enabled,true};
    const auto summary=spec::capture_bonus_row<16>(row,policy);
    return spec::resolve_window_bonus<16>(0,1,&summary,policy,key,position,
        spec::PreparedBonusFallback{&row,policy}).bonus;
}

struct ReferenceCache {
    unsigned width = 256;
    std::vector<float> keys,values;
    // Journal overwritten ring slots for a single speculative block.
    std::vector<float> old_keys,old_values;
    void prepare(unsigned window, unsigned end, unsigned rows) {
        keys.resize((window?window:end)*std::size_t{width});
        values.resize(keys.size());
        if (window) {
            old_keys.resize(rows*width);
            old_values.resize(rows*width);
            for (unsigned r=0; r<rows; ++r) {
                unsigned slot = (end-rows+r)%window*width;
                std::copy_n(keys.data()+slot,width,old_keys.data()+r*width);
                std::copy_n(values.data()+slot,width,old_values.data()+r*width);
            }
        }
    }
    void rollback(unsigned window, unsigned start, unsigned kept, unsigned rows) {
        if (!window) {
            keys.resize((start+kept)*std::size_t{width});
            values.resize(keys.size());
        } else for (unsigned r=kept; r<rows; ++r) {
            unsigned slot = (start+r)%window*width;
            std::copy_n(old_keys.data()+r*width,width,keys.data()+slot);
            std::copy_n(old_values.data()+r*width,width,values.data()+slot);
        }
    }
};

struct SlotSegment {
    unsigned slot = 0;
    unsigned pos = 0;
    std::span<const std::uint32_t> tokens;
};

struct SlotProposalInput {
    unsigned slot = 0;
    unsigned pos = 0;
    std::uint32_t anchor = 0;
};

class BatchOps {
public:
    virtual ~BatchOps() = default;
    virtual void prepare_slots(unsigned slots, unsigned context) = 0;
    virtual bool has_drafter() const = 0;
    virtual unsigned vocab_size() const = 0;
    virtual unsigned context_limit() const = 0;
    virtual unsigned prompt_tile_rows() const { return 256U; }
    virtual unsigned cohort_tile_rows() const { return 32U; }
    virtual unsigned draft_block_rows() const { return 16U; }
    virtual std::uint32_t prefill_slot(unsigned slot, unsigned pos,
                                       std::span<const std::uint32_t> tokens) = 0;
    virtual std::vector<std::uint32_t> batch_step(std::span<const SlotSegment> segments) = 0;
    virtual std::vector<std::uint32_t> batch_step_scored(std::span<const SlotSegment> segments) {
        return batch_step(segments);
    }
    virtual std::vector<std::uint32_t> propose_batch(std::span<const SlotProposalInput> slots) = 0;
    virtual std::vector<std::uint32_t> propose_batch(std::span<const SlotProposalInput> slots,
                                                     unsigned /*max_draft_rows*/) {
        return propose_batch(slots);
    }
    virtual void read_logits(unsigned row, std::span<float> out) = 0;
};

std::unique_ptr<serve::GenerationEngine> reference_engine(const std::filesystem::path& target,
                                                         const std::filesystem::path& draft,
                                                         dist::Transport* peer = nullptr, unsigned rank = 0, bool device_target = false,
                                                         dist::DeviceExchange* direct = nullptr, bool adaptive = false, bool wide = false,
                                                         std::optional<WindowPrices> prices = std::nullopt, bool tensor = false,
                                                         bool turbo = false);
std::unique_ptr<serve::GenerationEngine> reference_slot(serve::GenerationEngine& engine);
BatchOps* batch_ops(serve::GenerationEngine& engine);
void run_peer(serve::GenerationEngine& engine);
}
