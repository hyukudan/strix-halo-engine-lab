#pragma once

#include "strix/spec/lookup/index.hpp"

// Host-only, request-local suffix drafting. An immutable prompt can be shared by
// continuations. Only tokens selected by the target enter the generation index.
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace strix::spec {

inline constexpr std::uint32_t kSamMaxDraft = 16U;

struct SamLimits {
    // Budgets include the root. Reserve for the worst case (two states per
    // token). An oversized prompt keeps its tail. Generation slides by half.
    std::uint32_t prompt_states = 2U * (1U << 18) + 1U;
    std::uint32_t generation_states = 2U * (1U << 15) + 1U;
};

enum class SamSource : std::uint8_t { none, prompt, gen };

struct SamProposal {
    std::array<std::uint32_t, kSamMaxDraft> tokens{};
    std::uint32_t count = 0;
    std::uint32_t match_len = 0;
    SamSource source = SamSource::none;
    std::uint32_t hit_count = 0;  // earlier occurrences with a successor in the winning index
    std::uint64_t source_end = 0; // zero-based in the original prompt + generation

    [[nodiscard]] std::span<const std::uint32_t> ids() const noexcept {
        return std::span(tokens).first(count);
    }
};

class SamPrompt;
using SamPromptPtr = std::shared_ptr<const SamPrompt>;

// A cache owner can retain this handle with the corresponding token prefix.
// The index owns its retained tokens. No request or decoder state is shared.
[[nodiscard]] SamPromptPtr make_sam_prompt(std::span<const std::uint32_t> prompt,
                                           std::uint32_t max_states = SamLimits{}.prompt_states);

// Reuse only when the retained token range agrees at its original positions
// and the index fits the caller's budget.
// Returns the first unindexed position, or zero on a miss.
[[nodiscard]] std::size_t sam_prefix_size(const SamPromptPtr& prefix,
                                          std::span<const std::uint32_t> tokens,
                                          std::uint32_t max_states = SamLimits{}.prompt_states);

class DualSam final : public lookup::Index {
public:
    explicit DualSam(SamPromptPtr prompt, std::uint32_t generation_states = SamLimits{}.generation_states);
    explicit DualSam(std::span<const std::uint32_t> prompt, SamLimits limits = {});
    ~DualSam() override;
    DualSam(DualSam&&) noexcept;
    DualSam& operator=(DualSam&&) noexcept;

    [[nodiscard]] const SamPromptPtr& prompt() const noexcept;
    void append(std::uint32_t token) override;
    void commit(std::span<const std::uint32_t> tokens);
    // Absolute generation length, excluding the prompt. Rewinding is a cursor
    // move. A divergent append reclaims the abandoned branch's edits once.
    // False leaves the cursor unchanged (forward seek or history evicted).
    [[nodiscard]] bool rewind(std::uint64_t length) noexcept;
    [[nodiscard]] std::uint64_t oldest_generation() const noexcept;
    [[nodiscard]] std::uint64_t generated() const noexcept;
    // Constant-time confidence check, without visiting any occurrence set.
    [[nodiscard]] std::uint32_t match_length() const noexcept;
    // Longest suffix, then latest source end. Copies never read uncommitted
    // tokens. A generation overlap can repeat the observed period.
    [[nodiscard]] SamProposal propose(std::uint32_t gamma = kSamMaxDraft,
                                      std::span<const std::uint32_t> extra = {}) const noexcept;
    // Incremental suffix-cursor state for O(1)/token probe extension (bit-identical to repeated propose(1, extra)).
    // Valid only while the DualSam is not mutated (append/commit/rewind) between begin_probe and advance_probe.
    struct ProbeState {
        std::uint32_t gen_state = 0;
        std::uint32_t gen_length = 0;
        std::uint32_t prompt_state = 0;
        std::uint32_t prompt_length = 0;
        bool has_extra = false;
    };
    struct ProbeMatch {
        SamSource source = SamSource::none;
        std::uint32_t match_len = 0;
        std::uint32_t hit_count = 0;
        std::uint64_t source_end = 0;
    };
    [[nodiscard]] SamProposal begin_probe(std::uint32_t gamma, std::span<const std::uint32_t> extra,
                                          ProbeState& state) const noexcept;
    [[nodiscard]] ProbeMatch advance_probe(ProbeState& state, std::uint32_t token) const noexcept;
    [[nodiscard]] std::size_t prompt_bytes() const noexcept;
    [[nodiscard]] std::size_t generation_bytes() const noexcept;
    [[nodiscard]] std::size_t prompt_states() const noexcept;
    [[nodiscard]] std::size_t generation_states() const noexcept;

    // Index sees the contiguous retained tail. After a generation eviction
    // propose() can still use the separate, immutable prompt.
    [[nodiscard]] lookup::Match longest(std::span<const std::uint32_t> extra, std::uint32_t min_length,
                                       std::uint32_t want) const override;
    [[nodiscard]] std::size_t continuation(std::uint64_t source_end, std::span<const std::uint32_t> extra,
                                           std::span<std::uint32_t> out) const override;
    [[nodiscard]] std::uint32_t at(std::uint64_t position) const override;
    [[nodiscard]] std::uint64_t oldest() const noexcept override;
    [[nodiscard]] std::uint64_t tokens() const noexcept override;
    [[nodiscard]] std::size_t bytes() const noexcept override { return prompt_bytes() + generation_bytes(); }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::spec
