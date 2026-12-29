#pragma once
// Context copy/n-gram proposals for the MTP draft chain (host only, opt-in: --mtp-ngram-draft=ctx|copy).
// The production extension (strix/mtp_ngram_draft.hpp, D-047/D-055) is unchanged and stays the default;
// this drafter replaces its criteria: exact 2..16 token suffix with a majority vote, a cold-start prior,
// proposals after any confident prefix (including none), and copy-first chains that skip predictor
// forwards. Every candidate still passes the exact target verifier.
#include "strix/context_key_index.hpp"
#include "strix/spec/lookup/uncoupled_copy.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strix {
struct MtpContextDraftConfig {
    std::uint32_t min_suffix = 2, max_suffix = 16;
    std::uint32_t max_rows = 7;
    // An opt-in exploration prior: proposals can reach the verifier on a cold request.
    // The posterior is an estimate, never a target probability or an acceptance decision.
    double prior = 0.75, prior_weight = 1.0;
    double floor = 0.7;
    bool copy_edit = false; // prefer long prompt/output spans even over confident MTP drafts
    // copy/edit: a span replaces MTP drafts (or skips the predictor) only from an anchor of at least this many
    // tokens whose earlier occurrences all continue alike; ambiguous anchors (records, tables) only extend.
    std::uint32_t copy_anchor = 8;
    // Wide copy verify: the minimum unanimous anchor of a wide proposal (0 = copy_anchor; at most max_suffix).
    std::uint32_t wide_anchor = 0;
    // Chain copy (observe-only use, greedy): copy rows inside the ordinary verify window from the longest exact
    // history match of the last 3 tokens; a fresh copy needs chain_fresh matching tokens, a copy that resumes the
    // previous copy's source (an edit just interrupted it) chain_resume. 0 = off.
    std::uint32_t chain_fresh = 0, chain_resume = 5;
    // Copy-first skips the predictor (~9.5 ms of a ~88 ms R8 cycle) and pays every rejected copy row, so it needs a
    // learned chain row acceptance of at least this (t36: rewrite-py-es 203/203 rows -2.4 %, json 621/701 +1.2 %).
    double chain_first_accept = 0.95;
    // Optional replacement for the initial copy probe only. The verifier owns publication.
    std::uint32_t copy_probe_cap = 0U;  // Optional bound for the startup depth receipt.
    void (*copy_probe)(std::shared_ptr<lookup::UncoupledCopy>&, std::span<const std::uint32_t>,
                       std::size_t, std::span<const std::uint32_t>, std::vector<std::uint32_t>&) = nullptr;
};
// An observe-only drafter (the source of wide copy proposals: propose_wide needs a unanimous anchor of at least
// copy_anchor tokens, and its learned cells and edited transitions come only from such anchors) never reads what a
// shorter suffix teaches. Indexed by the copy anchor, each lookup walks only the positions that share the last
// copy_anchor tokens instead of every occurrence of a min_suffix-token key (on a 117K-token log prompt the bigram
// chains cost about 1-2 ms per cycle). Same wide proposals, same long-anchor cells. Chain copy keeps its own keys.
[[nodiscard]] inline MtpContextDraftConfig mtp_context_observe_config(MtpContextDraftConfig config) noexcept {
    if (!config.chain_fresh && config.copy_anchor > config.min_suffix && config.copy_anchor <= config.max_suffix)
        config.min_suffix = config.copy_anchor;
    return config;
}
struct MtpContextDraftStats {
    std::uint64_t cycles = 0;           // cycles with a primary host-only shadow proposal
    std::uint64_t scored_cycles = 0;    // primary shadows whose prefix reached emitted truth
    std::uint64_t shadow_right_rows = 0; // leading primary shadow rows equal to emitted truth
    std::uint64_t selected_cycles = 0, selected_rows = 0; // passed the proposal gate
    std::uint64_t copy_first_cycles = 0; // long-span proposals selected before any MTP forward
    std::uint64_t replaced_cycles = 0;   // copy/edit spans chosen over a confident MTP prefix
    std::uint64_t copy_first_declined = 0; // gated copy-first spans left to MTP (expected fewer accepted rows)
    std::uint64_t extended_cycles = 0;  // cycles with copy inputs actually delivered to the target
    std::uint64_t extension_rows = 0;   // delivered inputs, excludes padding and serial bonus rows
    std::uint64_t accepted_rows = 0;    // delivered copy inputs accepted by the exact target
    std::uint64_t learning_rows = 0;    // primary plus pending-only shadow observations
    // Wide copy verify (propose_wide): committed wide cycles and their accepted proposal rows, and
    // abandoned wide proposals (a row was rejected: the target restored its state and nothing was committed).
    std::uint64_t wide_cycles = 0, wide_rows_accepted = 0, wide_abandoned = 0;
    // copy/edit: proposals cut before an edited token, wide proposals refused because their span contains one.
    std::uint64_t edit_cuts = 0, wide_blocked = 0;
    // Chain copy: cycles with copy rows after the kept drafts, of them copy-first (no predictor forward), the copy
    // rows delivered and accepted.
    std::uint64_t chain_cycles = 0, chain_first_cycles = 0, chain_rows = 0, chain_accepted_rows = 0;
    std::uint64_t chain_established = 0; // cycles after which the output tail matched the history by >= chain_fresh
    // Chain copy rows the verifier compared with the target (accepted, or the first rejected one). Rows after a
    // rejected kept draft, a budget stop or an EOS were never compared and are not counted.
    std::uint64_t chain_observed_rows = 0;
};
class MtpContextDraft {
public:
    explicit MtpContextDraft(MtpContextDraftConfig config = {});
    void reset(std::span<const std::uint32_t> prompt);
    // copy/edit only: a long, gated context anchor can supply the whole chain
    // before GPU drafting. An unsuccessful probe does not count as a proposal.
    // `mtp_expected` (< 0 = no comparison) is the accepted rows an MTP cycle delivers on this request: the span
    // skips the predictor only when its expected accepted rows are higher, otherwise MTP drafts as usual.
    std::vector<std::uint32_t> begin_copy_cycle(std::uint32_t pending, std::size_t room,
        std::vector<double>& acceptance, double min_probability, double mtp_expected = -1.0);
    // Borrow the selected copy-first rows until the next drafter mutation (zero allocation).
    std::span<const std::uint32_t> begin_copy_cycle_view(std::uint32_t pending, std::size_t room,
        std::vector<double>& acceptance, double min_probability, double mtp_expected = -1.0,
        std::span<const std::uint32_t> stops = {});
    // room is the total bounded candidate capacity, including any kept MTP prefix.
    // Also probes from pending alone, so a rejected MTP prefix cannot prevent learning.
    // copy/edit replaces the confident MTP prefix with a longer context span only when the span's expected
    // accepted rows exceed `kept_expected` (the prefix's, from its draft probabilities; < 0 = no comparison).
    std::vector<std::uint32_t> begin_cycle(std::uint32_t pending, std::span<const std::uint32_t> drafts,
        std::size_t confident, std::size_t room, std::vector<double>& acceptance,
        double min_probability = 0.0, double kept_expected = -1.0);
    // Propose before the model runs. Any unused room can be drafted from the
    // returned prefix. Only finish_cycle adds verified target output to history.
    std::vector<std::uint32_t> begin_lookup_first(std::uint32_t pending, std::size_t room,
        std::vector<double>& acceptance);
    // Replace the predictor only when every admitted draft row clears the cohort's lookup gate.
    std::vector<std::uint32_t> begin_cohort_lookup_first(std::uint32_t pending, std::size_t room,
        std::vector<double>& acceptance, double gate);
    // Borrow the selected rows until the next drafter mutation so callers can reuse their own staging.
    std::span<const std::uint32_t> begin_cycle_view(std::uint32_t pending, std::span<const std::uint32_t> drafts,
        std::size_t confident, std::size_t room, std::vector<double>& acceptance,
        double min_probability = 0.0, double kept_expected = -1.0);
    [[nodiscard]] std::size_t kept_drafts() const noexcept { return shadow_.prefix.size(); }
    // copy/edit only: exactly `rows` context tokens after `pending` for one wide verify forward, or empty. Only a long
    // unanimous anchor (suffix >= copy_anchor, every earlier occurrence continuing alike) whose context continuation
    // has at least `rows` tokens, and whose learned acceptance cells (suffix 8+, unanimous; rows 0, 1-2 and 3+) are all
    // at least `min_acceptance`. A committed proposal is finished by finish_cycle like any other (wide counters, same
    // learning); an abandoned one by abandon_wide.
    std::vector<std::uint32_t> propose_wide(std::uint32_t pending, std::size_t rows, double min_acceptance = 0.9);
    // The wide proposal was verified but not committed: `truth` holds the target's selections of its leading rows up
    // to and including the first rejected row. The proposal is scored as a shadow against them (its leading rows
    // right, the rejected row wrong), so the acceptance cells learn the rejection; the context is unchanged (the
    // ordinary cycle that follows commits those tokens). No effect without an open wide proposal.
    void abandon_wide(std::span<const std::uint32_t> truth);
    [[nodiscard]] std::uint32_t wide_match_length() const noexcept { return wide_ ? shadow_.suffix : 0; }
    // Observe-only use: the proposal begin_cycle just built is not delivered; its shadows still learn at
    // finish_cycle, and no delivery counters are kept for it.
    void discard_selection() noexcept { selected_rows_ = 0; }
    // Roll back a copy-first selection (from begin_copy_cycle_view) when a cohort round falls back to a resident
    // device round instead of verifying the lookup copy.
    void discard_copy_selection() noexcept {
        if (!copy_shadow_.empty() && stats_.copy_first_cycles) --stats_.copy_first_cycles;
        copy_shadow_.clear();
        if (selected_rows_ != 0) {
            if (stats_.copy_first_cycles != 0) --stats_.copy_first_cycles;
            if (stats_.selected_cycles != 0) --stats_.selected_cycles;
            if (stats_.selected_rows >= selected_rows_) stats_.selected_rows -= selected_rows_;
            if (stats_.cycles != 0) --stats_.cycles;
            selected_rows_ = 0;
        }
        shadow_.clear();
        pending_probe_.clear();
    }
    // Chain copy (config.chain_fresh > 0). chain_extend: up to `rows` copy rows after `kept` (the drafts that stay
    // in the window), or empty; chain_first: when the previous cycle accepted every copy row it was given, the
    // next `rows` copy rows before any predictor forward (resume threshold), or empty. acceptance_out receives the
    // learned chain row acceptance per returned row. Either is finished by finish_cycle.
    std::vector<std::uint32_t> chain_extend(std::uint32_t pending, std::span<const std::uint32_t> kept, std::size_t rows,
        std::vector<double>& acceptance_out);
    std::vector<std::uint32_t> chain_first(std::uint32_t pending, std::size_t rows, std::vector<double>& acceptance_out);
    [[nodiscard]] bool chain_enabled() const noexcept { return config_.chain_fresh != 0; }
    // Learned chain row acceptance (prior 0.9 with weight 1): right / tried over the copy rows the verifier reached.
    // finish_cycle reads the reached rows from `emitted`: emitted[k] is the target's selection at candidate k.
    [[nodiscard]] double chain_acceptance() const noexcept { return chain_right_ / chain_tried_; }
    // Counts come from completed verification, never from proposal construction.
    void finish_cycle(std::span<const std::uint32_t> emitted, std::size_t verified_candidates = 0,
        std::size_t accepted_candidates = 0);
    [[nodiscard]] const MtpContextDraftStats& stats() const noexcept { return stats_; }
    // Learned acceptance per (suffix length 2/3/4-7/8+, unanimous anchor, row 0/1-2/3+).
    [[nodiscard]] double acceptance(std::uint32_t suffix, bool unanimous, std::size_t row) const;
    // Longest exact suffix, then token-wise majority continuation of matching historical spans.
    // Only committed context supplies continuation tokens; hash matches are checked exactly.
    std::vector<std::uint32_t> lookup(std::span<const std::uint32_t> extra, std::size_t length,
        std::uint32_t& suffix, std::uint32_t& support, std::uint32_t* occurrences = nullptr) const;
    // The same lookup into the caller's vector (cleared first): no allocation once the vector and the drafter's
    // scratch have grown. The suffix search of the committed context alone (empty `extra`) is kept until the context
    // changes, so the eligibility row of begin_copy_cycle and the cycle that follows search once. The scratch makes
    // lookups non-reentrant: one drafter serves one request thread.
    void lookup_into(std::span<const std::uint32_t> extra, std::size_t length, std::vector<std::uint32_t>& out,
        std::uint32_t& suffix, std::uint32_t& support, std::uint32_t* occurrences = nullptr) const;
private:
    void push(std::uint32_t token);
    [[nodiscard]] static std::size_t cell(std::uint32_t suffix, bool unanimous, std::size_t row) noexcept;
    MtpContextDraftConfig config_;
    bool copy_edit_first_;
    std::shared_ptr<lookup::UncoupledCopy> copy_history_;
    // Keep the probe through a device win to learn from the same committed truth.
    std::vector<std::uint32_t> copy_shadow_;
    std::vector<double> copy_tried_, copy_kept_;
    std::vector<std::uint32_t> context_;
    // Ends of every min_suffix-token key in context_; longer suffixes are measured on its candidates.
    ContextKeyIndex index_;
    std::vector<double> right_, tried_;
    bool started_ = false, wide_ = false;
    // copy/edit: context transitions (preceding token, token) the output replaced after a long unanimous anchor (an
    // edit being applied, e.g. a renamed identifier). Copy proposals stop before them; a wide span containing one is
    // not proposed. Keyed by the pair, not the token alone, so a frequent token is only blocked where it was edited.
    std::unordered_set<std::uint64_t> edited_;
    [[nodiscard]] static std::uint64_t edit_key(std::uint32_t previous, std::uint32_t token) noexcept {
        return (static_cast<std::uint64_t>(previous) << 32U) | token;
    }
    // Index of the first span token whose transition from its predecessor (`previous` before the first) was edited.
    [[nodiscard]] std::size_t first_edit(std::uint32_t previous, std::span<const std::uint32_t> span) const;
    std::size_t selected_rows_ = 0;
    // Chain copy state: the open proposal (rows after chain_kept_ drafts), the history position its first row was
    // copied from, whether the last finished copy was fully accepted, and the source position that copy reached.
    std::size_t chain_kept_ = 0, chain_rows_ = 0, chain_source_ = 0, chain_next_ = 0;
    bool chain_open_ = false, chain_established_ = false;
    double chain_right_ = 0.9, chain_tried_ = 1.0;
    std::vector<std::uint32_t> chain_copy(std::span<const std::uint32_t> extra, std::size_t rows, bool resume_only);
    // Longest exact history match (up to 64) of the last 3 tokens of history ++ extra; returns its source position.
    std::size_t chain_match(std::span<const std::uint32_t> extra, std::size_t& source) const;
    void chain_finish(std::size_t emitted_rows, std::size_t accepted_candidates);
    struct Shadow {
        std::vector<std::uint32_t> prefix, tokens;
        std::uint32_t suffix = 0; bool unanimous = false;
        // An empty shadow that keeps its storage for the next cycle.
        void clear() noexcept { prefix.clear(); tokens.clear(); suffix = 0; unanimous = false; }
    } shadow_, pending_probe_;
    // Lookup scratch (lookup_into, chain_match), reused by every call.
    mutable std::vector<std::uint32_t> key_scratch_, anchor_row_scratch_;
    mutable std::vector<std::pair<std::size_t, std::uint32_t>> found_scratch_;  // (end, exact common suffix)
    mutable std::vector<std::size_t> positions_scratch_;
    mutable std::vector<std::pair<std::uint32_t, std::size_t>> vote_scratch_;   // (token, position)
    // Suffix search of the committed context alone: continuation positions (ascending) and suffix length.
    // Invalidated by every context change (push, reset).
    mutable std::vector<std::size_t> anchor_positions_;
    mutable std::uint32_t anchor_suffix_ = 0;
    mutable bool anchor_valid_ = false;
    // Learns from the leading proposal rows against emitted truth (until the first wrong row).
    void score(const Shadow& s, std::span<const std::uint32_t> emitted, bool primary);
    MtpContextDraftStats stats_;
};
} // namespace strix
