#pragma once
#include "strix/serve/cohort_decode.hpp"

namespace strix::serve {
class BpeTokenizer;
class GenerationQueue;
}
namespace strix::deepseek41::serve {
// Device calls stay on the queue owner. A verify owns the flat target rows
// until commit supplies one kept length per group in the same order.
struct CudaBatchForward final : ::strix::serve::CohortBackend {

    using Group = ::strix::serve::CohortGroup;
    using Ids = std::span<const unsigned>;
    unsigned slots = 1, context = 4096, rows = 8, chunk = 512;
    std::function<unsigned(unsigned, Ids, bool, Ids, bool)> ingest;
    std::function<unsigned(unsigned, Ids)> lookup;
    std::function<void(unsigned)> reset;
    ::strix::serve::PrefillGroupCapacity prompt_group_capacity() const override;
    void prefill_group(std::span<const ::strix::serve::CohortPrompt>) override;
    std::function<void(std::span<const Group>, Ids, std::span<unsigned>)> forward;
    std::function<void(Ids)> keep;
    std::function<void(unsigned, unsigned, unsigned, std::vector<unsigned>&, std::vector<double>&)> draft;

    unsigned lanes() const override { return slots; }
    unsigned rows_per_forward() const override { return rows; }
    unsigned max_positions() const override { return context; }
    bool prefill_emits_first() const override { return true; }
    unsigned prefill_top(unsigned lane) override { return pending.at(lane); }
    void prefill(unsigned lane, Ids tokens, bool first) override;
    void prefill_request(unsigned lane, Ids tokens, bool first, const ::strix::serve::CohortPrefillScope&) override;
    void bind_cache_conversation(unsigned lane, std::string_view, bool retain) override { store.at(lane) = retain; }
    bool may_restore_prefix() const override { return bool(lookup); }
    std::uint64_t restore(unsigned lane, Ids prompt) override { return lookup ? lookup(lane, prompt) : 0U; }
    bool device_drafts() const override { return bool(draft); }
    void propose_round(std::span<const ::strix::serve::CohortProposal> proposals) override {
        for (const auto& proposal : proposals) pending.at(proposal.lane) = proposal.pending;
    }
    void propose(unsigned, unsigned, std::vector<unsigned>&, std::vector<double>&) override;
    ::strix::spec::ChainDrafter* lane_chain_drafter(unsigned, unsigned, std::uint64_t) override;
    void tune_lane_speculation(::strix::spec::BlockConfig&) const override;
    void seed_lane_speculation(::strix::spec::BlockDrafter&) const override;
    void propose(const ::strix::serve::CohortProposal&, std::vector<unsigned>&, std::vector<double>&) override;
    void verify(std::span<const Group> groups, Ids tokens, std::span<unsigned> top) override;
    void commit(Ids accepted) override;
    void release(unsigned lane) override { store.at(lane) = false; }
    void run(::strix::serve::GenerationQueue&, const std::function<void()>& ready = {});
    void listen(std::shared_ptr<const ::strix::serve::BpeTokenizer>, const std::string& host,
                unsigned port, const std::string& model_id, unsigned request_limit = 0);
private:
    std::shared_ptr<class Ds41LaneDraft> lanes_binding;
    std::array<unsigned, 16> pending{};
    std::array<bool, 16> store{};
    std::vector<unsigned> staged;
};
}
