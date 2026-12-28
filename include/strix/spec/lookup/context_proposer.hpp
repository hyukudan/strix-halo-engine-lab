#pragma once

#include "strix/spec/lookup/index.hpp"
#include "strix/spec/draft/dual_sam_policy.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace strix::spec {

inline constexpr std::uint32_t max_proposal = 64;  // longest lookup proposal (verify windows up to 65 rows)

struct Proposal {
    std::vector<std::uint32_t> tokens;  // empty: no proposal
    std::uint32_t match_length = 0;     // matched suffix length (resumed: run length followed by the cursor)
    std::uint64_t distance = 0;         // recency of the source occurrence
    bool resumed = false;               // continued from the copy cursor
    std::uint64_t run = 0;              // copy run id (a fresh source starts a new run; resumed proposals keep it)
    SamSource sam_source = SamSource::none;
    std::uint32_t hit_count = 0;
    [[nodiscard]] std::uint32_t bucket() const;  // survival bucket (fresh match class, or resumed run class)
};
inline constexpr std::uint32_t lookup_buckets = 6;  // fresh: match 2-3, 4-7, 8-15, 16+; resumed: run < 16, >= 16

struct ProposerConfig {
    strix::lookup::IndexConfig index{1U << 17, 64};  // 128K tokens: prompt + output of every suite task
    std::uint32_t min_match = 2;                     // shortest fresh match proposed
    std::uint32_t edit_copy_scan = 256;              // committed history to search on an ordinary lookup miss (0 disables)
    SamConfig dual_sam{};
    bool counter_continuation = true;                // constant-step numeric/periodic counter fallback on lookup miss
    bool defer_index = false;  // conditional lookup arm: replay commits on first use
};

class ContextProposer {
public:
    explicit ContextProposer(const ProposerConfig& config = {});
    // Emitted tokens, once each, in stream order (prompt first). Advances or drops the copy cursor.
    void commit(std::span<const std::uint32_t> tokens, const SamPromptPtr& shared_prompt = {});
    // Continuation of stream + extra (extra = a hypothetical prefix, e.g. a model draft to extend), at most max_len.
    [[nodiscard]] Proposal propose(std::span<const std::uint32_t> extra, std::uint32_t max_len);
    // The same into a caller-owned proposal (its token storage is reused across steps).
    void propose(Proposal& out, std::span<const std::uint32_t> extra, std::uint32_t max_len);
    [[nodiscard]] std::uint64_t tokens() const { return index_ ? index_->tokens() : sam_ ? sam_->tokens() : deferred_.size(); }
    [[nodiscard]] std::size_t bytes() const { return index_ ? index_->bytes() : sam_ ? sam_->bytes() : deferred_.capacity() * sizeof(std::uint32_t); }
    [[nodiscard]] SamMode sam_mode() const noexcept { return config_.dual_sam.mode; }
    [[nodiscard]] SamRoute sam_route() const noexcept { return choice_.route; }
    // A session may retain this immutable prefix and supply it on the next turn's first
    // commit. sam_prefix_size checks tokens and limits. Never retain the mutable cursor,
    // generation SAM or feedback across requests.
    [[nodiscard]] const SamPromptPtr& sam_prompt() const noexcept { return config_.dual_sam.prefix; }
    // Narrow the feedback to the rows actually delivered to the verifier.
    void observe_sam(std::uint32_t proposed, std::uint32_t accepted) noexcept;
    void reset_confidence() noexcept;

private:
    void materialize_index();
    std::vector<std::uint32_t> deferred_;
    void propose_edit(Proposal& out, std::size_t max_len) const;
    void propose_counter(Proposal& out, std::span<const std::uint32_t> extra, std::span<std::uint32_t> scratch) const;

    ProposerConfig config_;
    std::unique_ptr<strix::lookup::Index> index_;
    std::optional<DualSam> sam_;
    std::optional<SamPolicy> policy_;
    SamChoice choice_{};
    SamProposal pending_{};
    bool cursor_valid_ = false;
    std::uint64_t cursor_ = 0;  // source position whose successor is predicted to be the next emitted token
    std::uint32_t run_ = 0;     // tokens the cursor has followed (anchor match included)
    std::uint64_t run_id_ = 0;
};

// One confirmed row feeds a pipeline's shared lookup index. Its next row
// can be prepared while the other rank verifies the current token.
inline bool copy_next(ContextProposer& proposer, Proposal& scratch, std::uint32_t confirmed,
                      std::uint32_t& guess) {
    proposer.commit(std::span(&confirmed, 1U));
    proposer.propose(scratch, {}, 1U);
    if (scratch.tokens.empty()) return false;
    guess = scratch.tokens.front();
    return true;
}

}  // namespace strix::spec
