#pragma once
// An external block proposal source for a greedy verify window (shared, host, backend-neutral).
//
// A verify-window owner (the greedy MTP runtime, HipMtpGreedyRuntime::set_block_proposer) asks the proposer for
// candidate ids before it drafts by itself. A non-empty proposal replaces that cycle's own draft chain: the target
// verifies [pending, proposal...] in one window and commits 1 + accepted rows, exactly as it commits any other draft
// source's rows. An empty proposal leaves the cycle to the owner's own drafts. Every emitted id is the target's own
// selection, so the ids a proposer can change are none: only how many target rows one window commits.
//
// Lifecycle on the owner's thread, one call each per cycle:
//   propose(pending, position, depth, out)   before the cycle's drafts; `pending` is the id the target computes next,
//                                            at `position` (= the session frontier: every row below it is committed)
//   committed(cycle)                         after the cycle published its rows (also after a cycle the proposer did
//                                            not draft: its emitted ids still move the sequence)
//   abandoned()                              the cycle failed or was refused; nothing it drafted was committed, and
//                                            the owner's request ends with it
// Between requests of a served lane:
//   begin_sequence()                         the owner's state was reset for another request; whatever the proposer
//                                            learned from the previous sequence does not describe this one, also
//                                            when the new sequence starts at the position the previous one ended
// Home: shared (strix::spec).
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <span>
#include <string>
#include <vector>

namespace strix::spec {

// Canonical sparse law. Positive integer masses bound support by denominator,
// including for a full target row. Missing ids have mass zero.
class ExactDistribution {
public:
    static constexpr std::uint32_t denominator = 1U << 24;
    struct Entry {
        std::uint32_t token_id, mass;
    };

    explicit ExactDistribution(std::uint32_t id) : entries_{{id, denominator}} {}
    explicit ExactDistribution(std::vector<Entry> entries) : entries_(std::move(entries)) {
        auto remaining = denominator;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const auto [id, mass] = entries_[i];
            if (!mass || mass > remaining || (i && entries_[i - 1].token_id >= id))
                throw std::invalid_argument("expected increasing ids and positive bounded masses");
            remaining -= mass;
        }
        if (remaining) throw std::invalid_argument("incomplete probability mass");
    }

    [[nodiscard]] std::span<const Entry> support() const noexcept { return entries_; }
    [[nodiscard]] std::uint32_t mass(std::uint32_t id) const noexcept {
        const auto it = std::lower_bound(entries_.begin(), entries_.end(), id,
            [](Entry entry, std::uint32_t key) { return entry.token_id < key; });
        return it != entries_.end() && it->token_id == id ? it->mass : 0U;
    }

private:
    std::vector<Entry> entries_;
};

// tokens[i] is y_i. An absent sidecar denotes deterministic ids, including suffix copies.
struct ProposalView {
    std::span<const std::uint32_t> tokens;
    std::span<const ExactDistribution> q;

    [[nodiscard]] ExactDistribution distribution(std::size_t i) const {
        if (i >= tokens.size() || (!q.empty() && q.size() != tokens.size()))
            throw std::invalid_argument("unaligned proposal");
        return q.empty() ? ExactDistribution(tokens[i]) : q[i];
    }
};

struct BlockProposal {
    std::vector<std::uint32_t> tokens;  // candidate ids at position + 1, position + 2, ...
    std::vector<double> acceptance;     // per row, conditional on the earlier rows accepted; same size as tokens
    std::vector<ExactDistribution> q{};
    [[nodiscard]] ProposalView proposal() const noexcept { return {tokens, q}; }
    void clear() noexcept {
        tokens.clear();
        acceptance.clear();
        q.clear();
    }
};

struct BlockCycle {
    std::uint32_t pending = 0U;             // the id the cycle consumed (the proposal's anchor)
    std::uint64_t position = 0U;            // its position (the frontier before the cycle)
    std::span<const std::uint32_t> emitted; // the target's selections the cycle published, in order
    std::uint32_t verified = 0U;            // candidate rows the window evaluated
    std::uint32_t accepted = 0U;            // leading candidates equal to the target's selections
    bool proposed = false;                  // this proposer supplied the cycle's candidates
};

class BlockProposer {
public:
    virtual ~BlockProposer() = default;
    // Marginal verify cost divided by the fixed round cost. A negative
    // value restores the drafter's own prior on a reused request lane.
    virtual void set_relative_row_cost(double) noexcept {}
    // At most `depth` ids; `out` arrives cleared. Must not change target state.
    // Bind the counter key for this pass. Zero temperature restores greedy selection.
    virtual bool sampling(double temperature, std::uint64_t, bool = false) { return temperature == 0; }
    virtual void propose(std::uint32_t pending, std::uint64_t position, std::uint32_t depth, BlockProposal& out) = 0;
    virtual void committed(const BlockCycle& cycle) = 0;
    virtual void abandoned() noexcept = 0;
    // Optional: a proposer without per-sequence state has nothing to forget.
    virtual void begin_sequence() noexcept {}
};

// The accepted length of a greedy window: leading candidates equal to the selection of the row before them.
// selections[i] is the target's id after row i of [pending, candidates...]; rows past the shorter span are not read.
[[nodiscard]] constexpr std::uint32_t greedy_accepted_prefix(std::span<const std::uint32_t> candidates,
                                                             std::span<const std::uint32_t> selections) noexcept {
    std::uint32_t accepted = 0U;
    while (accepted < candidates.size() && accepted < selections.size() &&
           candidates[accepted] == selections[accepted])
        ++accepted;
    return accepted;
}

}  // namespace strix::spec
