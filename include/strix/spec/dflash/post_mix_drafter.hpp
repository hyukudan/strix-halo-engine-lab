#pragma once
// The resident block drafter (spec::dflash::Resident) over a post-mix tap target
// (src/spec/dflash/post_mix_target.hpp), behind a host interface: an entry point that owns a target whose tap point
// is one of the shared TargetTapPoint rows (PostMixDrafterBinding::tap_point, stream 0 of the post-mix rows unless
// declared otherwise) and whose embedding and head are resident checkpoint matrices (GGML Q8_0, Q5_1, Q4_K, Q6_K,
// interface and compiles no drafter kernel itself. The kernels are the shared drafter's, instantiated once per
// backend (src/spec/dflash/post_mix_drafter.hip on HIP, src/spec/dflash/post_mix_drafter.cu on CUDA).
//
// The head of the proposal rows (drafts only: the target verifies every emitted id):
//   - the stored head read in place, or a head image the binding holds (PostMixDrafterBinding::head, e.g. the
//     rot-lut matrix the target bound for its own head: strix/hip_rot_lut_draft_head.hpp);
//   - the shortlist head (STRIX_DFLASH_SHORTLIST_HEAD, strix/spec/dflash/shortlist_head.hpp) over either: the static
//     ids, the control ids and the hot-rare slots are scored and every other id is masked; a miss, a miss window or
//     an unfed lane routes the pass to the full head. The drafter feeds the head itself: the ids it observes
//     (acceptance arm) and the ids of every committed cycle (speculation arm).
//
// The tap plane is windowed (strix/spec/dflash/post_mix_ledger.hpp): a draft reads context_rows() rows before its
// anchor, so a target taps only the rows a later anchor can read (a tiled prompt block: prefill_tap_rows) and a
// committed row without taps delays the drafter until the held rows cover its context instead of closing it.
//
// Lifecycle of one sequence, all on the caller's thread:
//   capture(layer, rows, element_bytes, position, stream)   for each tapped layer of a computed position
//   commit(position)                                         the target committed the position
//   observe(token, position)                                 before the target computes `token` at `position`
// observe() runs the speculative loop of a fixed draft depth against the tokens the target itself commits
// (PostMixShadow below): the drafter proposes from an anchor, the following inputs of the target are compared with
// the proposal, and the round closes at the first difference. The target is never changed by a draft, so the ids of
// a run with the drafter equal the ids of a run without it; the record is the accepted length per round.
//
// A plane that cannot serve a draft (a position without its taps, a value that does not store finite, the capacity)
// closes with a reason and no draft is produced from it.
//
// Speculation (block_proposer()): the same drafter as the external proposal source of a greedy verify window
// (spec::BlockProposer through spec::dflash::BlockProposalController, strix/spec/dflash/block_proposal.hpp). The
// target computes rows ahead of its frontier (a verify window of 1 + candidates rows); capture() stores them and the
// proposer commits the plane by the target's frontier at each cycle, so the taps of the accepted tail are the ones the
// next proposal reads. A drafter serves one of the two arms: observe() or block_proposer(), never both.
// Home: shared (strix::spec::dflash).
#include "strix/engine_profile.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/spec/block/parallel_drafter.hpp"
#include "strix/spec/dflash/block_proposal.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/draft_head.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/spec/dflash/post_mix_capture.hpp"
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/dflash/shortlist_head.hpp"
#include "strix/spec/dflash/width_planner.hpp"
#include "strix/spec/target_tap.hpp"
#include "strix/spec/verify/block_proposer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::spec::dflash {

// Bytes of a [rows][width] table of GGML tensor type `ggml_type` the drafter reads in place (0 F32, 1 F16, 7 Q5_1,
// 8 Q8_0, 12 Q4_K, 14 Q6_K, 30 BF16). 0: a type or a width (not a whole number of blocks per row) it does not read.
[[nodiscard]] std::uint64_t post_mix_table_bytes(std::uint32_t ggml_type, std::uint32_t rows, std::uint32_t width) noexcept;
// The format's name for records ("q8_0", ...; "unsupported" for a type the drafter does not read).
[[nodiscard]] const char* post_mix_table_name(std::uint32_t ggml_type) noexcept;

struct PostMixDrafterBinding {
    std::filesystem::path directory;       // config.json + model.safetensors of the drafter
    profile::Name tier = profile::Name::standard;
    std::uint32_t hidden = 0U, streams = 0U, target_layers = 0U, vocab = 0U;
    std::uint32_t max_positions = 0U;      // logical position limit of the committed tap plane
    // Which H-wide row of a tapped layer the drafter was trained on (strix/spec/target_tap.hpp): stream 0 of the
    // post-mix rows, their mean over the streams, or the next layer's collapsed block input.
    spec::TargetTapPoint tap_point = spec::TargetTapPoint::post_mix_stream0;
    // The target's own tables on the device in their checkpoint layout, [rows][hidden] of the GGML tensor type
    // *_ggml_type (post_mix_table_bytes gives the bytes the drafter reads). The stored head may be absent
    // (head_table == nullptr) when `head` supplies an image.
    const std::uint8_t* embed = nullptr;
    std::uint32_t embed_rows = 0U;
    std::uint32_t embed_ggml_type = 8U;
    const std::uint8_t* head_table = nullptr;
    std::uint32_t head_ggml_type = 8U;
    // Optional head image the proposal rows are scored through instead of the stored head, owned by the caller and
    // alive for the drafter's lifetime (strix/spec/dflash/draft_head.hpp).
    DraftHead* head = nullptr;
    // The drafter's device stream, owned by the caller and alive for the drafter's lifetime. nullptr: the default
    // stream, which serves eager passes only (a requested draft graph is declined by name: the runtime records no
    // graph on the default stream).
    void* stream = nullptr;
    ParallelDrafter* parallel = nullptr;  // optional single-lane executor on that same stream
    // Shortlist head policy of the model (STRIX_DFLASH_SHORTLIST_HEAD). Unset: the switch is refused by name.
    shortlist::Geometry shortlist{};
    shortlist::PressureConfig pressure{};
    // The model's policy turns the shortlist head on under FAST / TURBO when the switch is unset (an explicit
    // STRIX_DFLASH_SHORTLIST_HEAD=0 restores the full head on every pass). Needs `shortlist` and `pressure`.
    bool shortlist_default = false;
    // Width planner policy of the model on this route (strix/spec/dflash/width_planner.hpp; the block and the lane
    // slots are the drafter's own). Set: the speculation arm plans each round's verify width from the pass's own
    // selector probabilities and feeds the planner's cost model; width_cut applies the plan to the proposal (false:
    // the plan is recorded and the proposal keeps its drafted depth).
    std::optional<WidthPlannerConfig> width_planner;
    bool width_cut = false;
    // Adaptive width of the speculation arm (block_proposal.hpp, block-width-adapt-v1): recent per-row acceptance,
    // the burst gears of `width_planner` (when it is set) bounding the ids one pass proposes, and the arbitration
    // between this source and the window owner's own drafts by measured tokens per ms. Scheduling only.
    bool width_adapt = false;
    // Pass carry of the speculation arm (block_proposal.hpp, block-pass-carry-v1): with `width_adapt` and the gears
    // of `width_planner`, one pass drafts the gear's ids and the ids past the route's widest verify window are the
    // next cycle's candidates when the window accepted every id and the target's next id is the drafted one.
    // Scheduling only. Off: a pass drafts what one window takes.
    bool pass_carry = false;
    // Model policy cap for a carried pass (anchor included), independent of the verify route's block.
    // 0: use the checkpoint's native block. The admitted checkpoint always bounds the pass too.
    std::uint32_t pass_max_block = 0U;
    // Optional images of the drafter's projection matrices (packed_projector.hpp), owned by the caller and alive for
    // the drafter's lifetime. nullptr: the drafter uploads and runs its BF16 matrices.
    PackedProjector* projector = nullptr;
    // Optional ring storage, step-local tap copies and feedback on adaptive verification.
    profile::drafter::PostMixSchedule schedule{};
};

// Accepted length per round of the fixed-depth loop: tokens per round = accepted + 1.
struct PostMixShadowStats {
    std::uint64_t rounds = 0U, proposed = 0U, accepted = 0U;
    std::vector<std::uint64_t> accepted_histogram;  // [accepted length] -> rounds, 0 .. depth
    double draft_ms = 0.0;                           // wall of the draft calls (enqueue + id read)
    std::uint64_t waited = 0U;                       // anchors the plane did not serve yet (its held rows did not
                                                     // cover the drafter's context); `waiting` names the last reason
    std::string waiting;
    std::string closed;                              // empty: the plane was never closed

    [[nodiscard]] double tokens_per_round() const noexcept {
        return rounds == 0U ? 0.0 : 1.0 + static_cast<double>(accepted) / static_cast<double>(rounds);
    }
    [[nodiscard]] std::string json() const {
        std::string out = "{\"rounds\":" + std::to_string(rounds) + ",\"proposed\":" + std::to_string(proposed) +
            ",\"accepted\":" + std::to_string(accepted) + ",\"waited\":" + std::to_string(waited) +
            ",\"accepted_histogram\":[";
        for (std::size_t i = 0U; i < accepted_histogram.size(); ++i)
            out += (i ? "," : "") + std::to_string(accepted_histogram[i]);
        char number[64];
        std::snprintf(number, sizeof number, "%.4f", tokens_per_round());
        out += std::string("],\"tokens_per_round\":") + number;
        std::snprintf(number, sizeof number, "%.3f", rounds == 0U ? 0.0 : draft_ms / static_cast<double>(rounds));
        out += std::string(",\"draft_ms_per_round\":") + number + ",\"waiting\":\"" + waiting + "\",\"closed\":\"" +
               closed + "\"}";
        return out;
    }
};

// The round bookkeeping of observe(), separate from the device so a host test states it: `propose(anchor, position,
// depth)` returns the proposal for positions position + 1 .. position + depth and `accept(emitted)` receives the
// accepted ids plus the id that closed the round (ChainDrafter::accept).
class PostMixShadow {
public:
    explicit PostMixShadow(std::uint32_t depth) : depth_(depth) { stats_.accepted_histogram.assign(depth + 1U, 0U); }

    // `token` is the id the target is about to compute at `position`; positions below it are committed.
    // A position that does not follow the previous one (a rewound or restarted sequence) drops the open round
    // without a record; restarted() then holds until the next proposal has been made (it is true inside propose).
    template <class Propose, class Accept>
    void observe(std::uint32_t token, std::uint64_t position, bool draft_here, Propose&& propose, Accept&& accept) {
        if (seen_ && position != next_) drop();
        seen_ = true;
        next_ = position + 1U;
        if (open_) {
            const auto index = static_cast<std::size_t>(position - base_ - 1U);
            emitted_.push_back(token);
            // Accepted so far: the round closes on the first id that differs or that follows the last proposal.
            if (index < proposal_.size() && proposal_[index] == token) return;
            const auto length = emitted_.size() - 1U;
            ++stats_.rounds;
            stats_.proposed += proposal_.size();
            stats_.accepted += length;
            ++stats_.accepted_histogram[std::min<std::size_t>(length, depth_)];
            accept(std::span<const std::uint32_t>(emitted_));
            open_ = false;
        }
        if (!draft_here) return;
        proposal_.clear();
        propose(token, position, depth_, proposal_);
        restarted_ = false;
        if (proposal_.size() > depth_) proposal_.resize(depth_);
        emitted_.clear();
        base_ = position;
        open_ = !proposal_.empty();
    }

    // Drops the open round without a record: the drafter cannot follow the target from here (the plane does not
    // serve the next anchor). The next proposal starts the drafter's sequence again.
    void drop() noexcept {
        open_ = false;
        restarted_ = true;
    }
    [[nodiscard]] bool open() const noexcept { return open_; }
    [[nodiscard]] bool restarted() const noexcept { return restarted_; }
    [[nodiscard]] std::uint32_t depth() const noexcept { return depth_; }
    [[nodiscard]] PostMixShadowStats& stats() noexcept { return stats_; }
    [[nodiscard]] const PostMixShadowStats& stats() const noexcept { return stats_; }

private:
    std::uint32_t depth_;
    bool open_ = false, restarted_ = false, seen_ = false;
    std::uint64_t base_ = 0U, next_ = 0U;
    std::vector<std::uint32_t> proposal_, emitted_;
    PostMixShadowStats stats_;
};

class PostMixDrafter {
public:
    // Throws when the drafter's config does not bind to the target (width, vocabulary, a capture id outside the
    // target's layers, a geometry outside the resident plan) or its weights do not load.
    explicit PostMixDrafter(const PostMixDrafterBinding& binding);
    ~PostMixDrafter();
    PostMixDrafter(const PostMixDrafter&) = delete;
    PostMixDrafter& operator=(const PostMixDrafter&) = delete;

    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] bool taps(std::uint32_t layer) const noexcept;
    [[nodiscard]] spec::TargetTapPoint tap_point() const noexcept;
    // The tap row of `layer` at `position` from its source row, enqueued on `producer` (the stream that wrote the
    // row; nullptr: the default stream): the post-mix row [streams][hidden] of `layer` for the post-mix points, the
    // block input row [hidden] of layer + 1 for block_input. element_bytes: 2 = BF16, 4 = FP32.
    void capture(std::uint32_t layer, const void* mixed, unsigned element_bytes, std::uint64_t position, void* producer);
    // A window or prompt observer submits the rows of one step and flushes before the target reuses its arena.
    void capture_step_row(const PostMixTapRow& row);
    void finish_step();
    void commit(std::uint64_t position);
    // The target committed every position below `end` (rows a block or a window computed ahead of the frontier and
    // their taps): waits for the device, then publishes the plane. A no-op when the plane is already at or past
    // `end`. False: the plane is closed.
    bool commit_through(std::uint64_t end);
    // Ids of the sequence the target did not generate and observe() does not see (a prompt a target computes in
    // blocks): context of the shortlist head, so their rare ids are candidates. Never required; ids observe() also
    // receives may be repeated here.
    void context_tokens(std::span<const std::uint32_t> ids);
    // Plane rows before an anchor a draft reads (the drafter's sliding context; 0: every row): what a target passes
    // to prefill_tap_rows as `keep`.
    [[nodiscard]] std::uint32_t context_rows() const noexcept;
    // Install a per-request tap floor before any target row is consumed.
    [[nodiscard]] bool tap_tail() const noexcept;
    // Before the target computes `token` at `position` (generated = the id was chosen by the target, not supplied).
    void observe(std::uint32_t token, std::uint64_t position, bool generated);
    [[nodiscard]] const PostMixShadowStats& stats() const noexcept;
    // The speculation arm: the proposer a verify-window owner binds (the same object on every call). Its first call
    // fixes the arm; observe() then throws, as block_proposer() does after observe().
    [[nodiscard]] std::shared_ptr<spec::BlockProposer> block_proposer();
    // Rounds of the speculation arm (empty record before block_proposer()).
    [[nodiscard]] BlockProposalStats block_stats() const;
    // The head and the planner of this drafter as one JSON object: the head's name, the shortlist head's passes,
    // fallbacks and hit rate (bound: whether the shortlist head runs), the width planner's plans and cuts.
    [[nodiscard]] std::string head_json() const;

private:
    struct Impl;
    friend struct SpeculationOps;  // the speculation arm's drafter operations (post_mix_drafter_impl.hpp)
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::spec::dflash
