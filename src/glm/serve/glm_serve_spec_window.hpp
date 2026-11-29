#pragma once
// Batched self-speculation (G2) of sampled requests: the per-window sampling flags of spec_verify, the sampled drafts
// of spec_draft and the decision of one verify window. Host-only; both engine adapters (the server's EngineOps and the
// CPU tests' fake pair) decide every window through decide_spec_window, so the host tests run the server's rule.
//
// A sampled window is decided as the single-request route decides its verify window (glm_spec_run.cpp with
// DecodePolicy::pick_targets): the lead's sampler decides the rows plain sampling would process (anchor row first,
// at most the window's budget, never a non-finite row) over both ranks' vocabulary slices
// (strix::serve::decide_pair_window), and both ranks then commit exactly the accepted drafts plus the token of the first
// row that did not accept (spec::accept_decided). Greedy windows keep spec::accept_greedy on the merged argmax ids.
// Coupled acceptance samples every row with the uniform of its absolute position, so a sampled request's tokens are
// those of plain sampling of the same seed whatever its window sizes, drafts or neighbouring slots are, as long as the
// multi-slot verify rows equal the plain-step rows bit for bit (device gate). Rejection acceptance reads the
// distribution each draft was drawn from (SlotSpec::kept, the lead's), so its drafts must have been drawn
// (kRunSampleDrafts) under the same flags.
#include "glm/serve/glm_serve_control.hpp"
#include "glm/spec/glm_spec_host.hpp"
#include "strix/serve/pair_sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::glm::serve {

// The round's sampling exchanges over the pair channel in one message index space (every window decision and draft of
// one command, in the same order on both ranks).
struct SampleWire {
    Channel* ch = nullptr;
    std::uint64_t chunk = 0;
    void floats(std::span<const float> send, std::span<float> receive) { ch->exchange_sampling_logits(send, receive, chunk++); }
    void words(std::span<const std::uint32_t> send, std::span<std::uint32_t> receive) {
        ch->exchange_sampling_words(send, receive, chunk++);
    }
};

// One draft drawn across the pair for the token at `position` (strix::serve::pick_pair_draft): read_row() is this rank's
// slice of the drafter row; the lead's draft with its distribution goes to `kept` (rejection reads it).
template<class Read>
std::uint32_t draw_spec_draft(const SampledRun& run, SampleWire& wire, std::size_t follower_width, std::size_t vocabulary,
                              std::uint64_t position, Read&& read_row, strix::TokenDraft* kept) {
    const bool lead = run.sampler != nullptr;
    return strix::serve::pick_pair_draft(lead, follower_width, vocabulary, run.sampler, position, std::forward<Read>(read_row),
        [&](std::span<const float> a, std::span<float> b) { wire.floats(a, b); },
        [&](std::span<const std::uint32_t> a, std::span<std::uint32_t> b) { wire.words(a, b); }, lead ? kept : nullptr);
}

// One window of a spec_verify on this rank. The window's anchor is at `anchor_pos`, its drafts propose the tokens at
// anchor_pos + 1 ..; `target` holds the merged argmax ids of its rows (one per row; a sampled window overwrites the
// rows it decides), first_flag its first non-finite row (spec::kNoFlag: none), budget the tokens it may still emit.
// flags 0: greedy acceptance. Sampled (lead: `choice` holds its sampler and stop ids; `kept` the drawn drafts under
// rejection): rows decided by the lead's sampler, read(r) = this rank's vocabulary slice of window row r. Throws where
// plain decoding aborts (a required non-finite row).
template<class Read>
strix::glm::spec::Accepted decide_spec_window(std::uint32_t flags, bool lead, std::size_t follower_width, std::size_t vocabulary,
                                              const strix::serve::PairSamplingRow* choice, std::uint64_t anchor_pos,
                                              std::span<const std::uint32_t> drafts, std::span<const strix::TokenDraft> kept,
                                              std::span<std::uint32_t> target, unsigned first_flag, std::uint32_t budget,
                                              SampleWire& wire, Read&& read) {
    namespace sp = strix::glm::spec;
    if (target.size() != drafts.size() + 1U || budget == 0) throw std::logic_error("spec window: rows / budget");
    sp::Accepted acc;
    const unsigned rows = std::min({static_cast<unsigned>(drafts.size()) + 1U, first_flag, static_cast<unsigned>(budget)});
    if (flags == 0 || rows == 0) {  // greedy, or a sampled window whose anchor row is non-finite (aborts as plain)
        acc = sp::accept_greedy(drafts, target, first_flag, sp::Terminal{sp::kNoFlag, budget});
    } else {
        if (lead && (choice == nullptr || choice->sampler == nullptr)) throw std::logic_error("spec window: sampled window without a sampler");
        std::vector<strix::TokenDraft> td(drafts.size());
        for (std::size_t i = 0; i < drafts.size(); ++i) {
            if (lead && (flags & kRunRejection) != 0) {  // rejection reads the distribution each draft was drawn from
                if (i >= kept.size() || kept[i].token != drafts[i] || kept[i].position != anchor_pos + 1U + i)
                    throw std::logic_error("spec window: a rejection window's draft was not drawn by the sampler");
                td[i] = kept[i];
                continue;
            }
            td[i].position = anchor_pos + 1U + i;  // coupled: only the draft token is read
            td[i].token = drafts[i];
        }
        const auto window = strix::serve::decide_pair_window(lead, follower_width, vocabulary, lead ? choice->sampler : nullptr,
            anchor_pos + 1U, std::span<const strix::TokenDraft>(td), rows,
            lead ? choice->stops : std::span<const std::uint32_t>{}, std::forward<Read>(read),
            [&](std::span<const float> a, std::span<float> b) { wire.floats(a, b); },
            [&](std::span<const std::uint32_t> a, std::span<std::uint32_t> b) { wire.words(a, b); });
        const auto& tokens = window.tokens;
        // As the single-request route: rows 0 .. accepted - 1 accepted, row `accepted` decided the last token, or all
        // `rows` rows accepted (no bonus row was read; only at the window's end or an accepted stop id).
        if (tokens.empty() || tokens.size() > rows || window.accepted > drafts.size() || window.accepted > tokens.size() ||
            window.accepted + 1U < tokens.size() || (window.accepted == tokens.size() && tokens.size() != rows && !window.stop))
            throw std::logic_error("spec window: the window decided no row, too many, or left a required row undecided");
        std::copy(tokens.begin(), tokens.end(), target.begin());
        acc = sp::accept_decided(drafts, target, window.accepted, first_flag,
                                 sp::Terminal{window.stop ? tokens.back() : sp::kNoFlag, budget});
    }
    if (acc.abort) throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
    return acc;
}

}  // namespace strix::glm::serve
