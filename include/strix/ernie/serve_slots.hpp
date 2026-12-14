#pragma once

#include "strix/ernie/pair_session.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_book.hpp"
#include "strix/session/state_image.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

// One-node ERNIE serving on the shared FixedKvCohort: the resident rank runs all 43 layers and the head for every lane,
// and one cohort round is one grouped device forward (rows of several slots packed in one step, each slot attending its own
// KV history). The layer pair uses the same device forward over each rank's layers.
namespace strix::ernie::pair {

inline constexpr std::uint32_t kServeRows = serve_verify_rows(kLegacyServeSlots);

// Layout upper bound per model row: a MLA KV row and its 128 FP32 index entries.
inline constexpr std::uint64_t kStateBytesPerRow = kLayers * (576U * sizeof(std::uint16_t) + 128U * sizeof(float));

struct ServeSnapshot {
    std::uint32_t rows;
    // A view can include generated sparse rows. Only its leading
    // prompt-equivalent rows may be installed by restore_lane.
    std::uint32_t reusable_rows;
    std::vector<std::byte> image;
};

// The rows of `prompt` a lane may keep from the rows it retained (`retained`: the tokens of those rows): the common
// prefix, at most prompt.size() - 1 (the last prompt row is always read by a prefill call, which decides the first id),
// cut to the HCA compressor group (kPoolRows): a resumed prefill then starts on a group boundary, so every attention piece
// and pooled row of the suffix is the one the cold prompt computes. One rule for one node (LocalSlots) and the layer pair
// (the lead's ResidentSlots; the follower checks the same rows against its own frontier).
[[nodiscard]] inline std::uint64_t retained_prefix_rows(std::span<const std::uint32_t> retained,
                                                        std::span<const std::uint32_t> prompt) noexcept {
    if (prompt.empty()) return 0U;
    const auto common = std::mismatch(retained.begin(), retained.end(), prompt.begin(), prompt.end());
    const auto rows = std::min(static_cast<std::size_t>(common.first - retained.begin()), prompt.size() - 1U);
    return rows - rows % kPoolRows;
}

// A pair lane that may run the model drafter keeps its draft context: the drafter reads the taps of the last
// `sliding_window` prompt rows, which only the forward of the suffix writes (FollowerDraft::resume). Cap the kept rows so
// that window lies in the suffix (at most one more compressor group of prefill); 0 keeps nothing.
inline constexpr auto kDraftWindowRows = model::narrow<std::uint32_t>(draft_data::attention::sliding_window);
[[nodiscard]] constexpr std::uint64_t draft_preserving_rows(std::uint64_t rows, std::uint64_t prompt_rows) noexcept {
    if (prompt_rows <= kDraftWindowRows) return 0U;
    const auto cap = prompt_rows - kDraftWindowRows;
    return std::min(rows, cap - cap % kPoolRows);
}

// Committed-frontier book of the local rank: the SlotBook plans grouped rows, commit rolls rejected rows back.
template<class Device>
class ServeState {
public:
    ServeState(Device& device, std::uint32_t slots, std::uint32_t context, FollowerDraft draft = {},
               std::vector<FollowerDraft> slot_drafts = {}, FollowerDraftLanes draft_lanes = {})
        : device_(device), drafts_(std::move(slot_drafts)), draft_lanes_(std::move(draft_lanes)), live_(slots, false) {
        book_.configure(slots, context, serve_verify_rows(slots));
        drafts_.resize(slots);
        if (draft.start) drafts_.front() = std::move(draft);
    }

    const session::SlotBook& book() const { return book_; }
    void reset(std::uint32_t lane, std::uint32_t draft_rows) {
        if (!book_.pending().empty()) throw std::logic_error("ernie serve: reset during verify");
        book_.reset(lane);
        device_.select_slot(lane);
        device_.reset();
        live_[lane] = draft_rows != 0U && drafts_[lane].start && drafts_[lane].start(draft_rows);
    }
    void rewind(std::uint32_t lane, std::uint32_t rows) {
        if (!book_.pending().empty() || rows > book_.committed(lane) || rows % kPoolRows != 0U)
            throw std::logic_error("ernie serve: invalid retained frontier");
        device_.select_slot(lane);
        device_.rewind(rows);
        book_.set_committed(lane, rows);
        retire_draft(lane);
    }
    std::span<const session::SlotBook::Group> plan(std::span<const ServeGroup> groups, bool prompt) {
        if (!book_.pending().empty()) throw std::logic_error("ernie serve: unresolved verify");
        extents_.clear();
        for (const auto& g : groups) {
            if (g.scores > 2U || (!prompt && g.extent.rows > verify_room(book_.committed(g.extent.slot))))
                throw std::invalid_argument("ernie serve: invalid grouped row policy");
            extents_.push_back(g.extent);
        }
        return book_.plan(extents_, prompt ? kMaxRows : book_.max_rows());
    }
    void finish(bool prompt) {
        if (prompt)
            for (const auto& g : book_.planned())
                if (live_[g.slot]) drafts_[g.slot].keep(g.pos0, g.rows);
        book_.finish(prompt);
    }
    void commit(std::span<const std::uint32_t> kept) {
        book_.check_accept(kept);
        const auto& pending = book_.pending();
        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto& g = pending[i];
            if (kept[i] != g.rows) {
                device_.select_slot(g.slot);
                device_.rewind(g.pos0 + kept[i]);
            }
            if (live_[g.slot]) drafts_[g.slot].keep(g.pos0, kept[i]);
        }
        book_.commit(kept);
    }
    void restored(std::uint32_t lane, std::uint32_t rows) {
        if (!book_.pending().empty()) throw std::logic_error("ernie serve: restore during verify");
        book_.set_committed(lane, rows);
        retire_draft(lane);
    }
    bool draft_live(std::uint32_t lane) const { return live_.at(lane); }
    void retire_draft(std::uint32_t lane) {
        if (live_[lane] && drafts_[lane].live) drafts_[lane].live(false);
        live_[lane] = false;
    }
    void propose(std::uint32_t lane, std::span<const float> embeddings, std::uint32_t anchor, std::span<std::uint32_t> out) {
        const auto position = book_.committed(lane);
        if (!live_[lane] || !book_.pending().empty() || out.empty() || out.size() > dspark_declaration.max_k ||
            position + dspark_declaration.block > draft_data::drafter::policy::context_positions)
            throw std::logic_error("ernie serve: invalid draft proposal");
        drafts_[lane].propose(embeddings, anchor, position, out);
    }
    // The proposals of several lanes (draft_lanes): each lane is checked as propose() checks it, then one call of the
    // lanes hook drafts them all (without the hook, each lane's own hook in order).
    [[nodiscard]] bool lanes_draft() const { return static_cast<bool>(draft_lanes_); }
    void propose_lanes(std::span<DraftLane> lanes) {
        for (auto& lane : lanes) {
            const auto position = book_.committed(lane.lane);
            if (!live_.at(lane.lane) || !book_.pending().empty() || lane.ids.empty() ||
                lane.ids.size() > dspark_declaration.max_k ||
                position + dspark_declaration.block > draft_data::drafter::policy::context_positions)
                throw std::logic_error("ernie serve: invalid draft proposal");
            lane.position = position;
        }
        if (draft_lanes_) {
            draft_lanes_(std::span<const DraftLane>(lanes));
            return;
        }
        for (const auto& lane : lanes) drafts_[lane.lane].propose(lane.embedding, lane.anchor, lane.position, lane.ids);
    }

private:
    Device& device_;
    std::vector<FollowerDraft> drafts_;
    FollowerDraftLanes draft_lanes_;
    std::vector<bool> live_;
    session::SlotBook book_;
    std::vector<session::SlotRows> extents_;
};

// Adapter of the shared FixedKvCohort for a resident rank that holds the complete model (no link).
template<class Device>
class LocalSlots {
public:
    static constexpr bool stage_whole_round = true;

    // draft_lanes: the drafter's multi-lane form (DsparkBinding::lane_hook); empty keeps one proposal call per lane.
    LocalSlots(Device& device, Settings settings, std::uint32_t slots, FollowerDraft draft = {},
               bool resident_reuse = true, std::vector<FollowerDraft> slot_drafts = {}, bool opt_in_group_burst = false,
               FollowerDraftLanes draft_lanes = {})
        : device_(device), settings_(std::move(settings)),
          state_(device, slots, settings_.context, std::move(draft), std::move(slot_drafts), std::move(draft_lanes)),
          lanes_(slots), resident_reuse_(resident_reuse), opt_in_group_burst_(opt_in_group_burst) {}

    void allocate_slots(std::uint32_t slots) const {
        if (slots != lanes_.size()) throw std::logic_error("ernie serve: inconsistent slot plan");
    }
    bool final_logits_supported() const { return true; }
    std::uint32_t logit_width() const { return static_cast<std::uint32_t>(draft_data::dims::vocab); }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        read_slot_logits(groups_.at(row).extent.slot, row, out);
    }
    void read_slot_logits(std::uint32_t lane, std::uint32_t row, std::span<float> out) const {
        const auto& group = groups_.at(row);
        const auto& scores = reply_.scores.at(row);
        const auto rows = group.scores == 2U ? group.extent.rows : 1U;
        if (!reply_ready_ || failed_ || group.extent.slot != lane || !group.scores || out.size() != logit_width() ||
            scores.size() != std::size_t{rows} * logit_width())
            throw std::logic_error("ernie serve: missing score row");
        std::ranges::copy(std::span(scores).last(out.size()), out.begin());
    }
    void read_slot_window_logits(std::uint32_t slot, std::uint32_t row, std::span<float> out) const {
        const auto group = std::ranges::find_if(groups_, [slot](const auto& g) { return g.extent.slot == slot; });
        if (!reply_ready_ || failed_ || group == groups_.end() || !group->scores || row >= group->extent.rows ||
            (group->scores == 1U && row != group->extent.rows - 1U))
            throw std::logic_error("ernie serve: missing scored window");
        const auto& scores = reply_.scores.at(static_cast<std::size_t>(group - groups_.begin()));
        const auto rows = group->scores == 2U ? group->extent.rows : 1U;
        const auto offset = group->scores == 2U ? std::size_t{row} * logit_width() : 0U;
        if (out.size() != logit_width() || scores.size() != std::size_t{rows} * logit_width())
            throw std::logic_error("ernie serve: missing window score row");
        std::ranges::copy(std::span(scores).subspan(offset, out.size()), out.begin());
    }
    // Per-request score policy: 0 = ids, 1 = final scores, 2 = all verification scores.
    void bind_slot(std::uint32_t lane, std::uint64_t, std::span<const std::uint32_t> traits) {
        if (traits.size() > 1U || (!traits.empty() && traits.front() > 2U))
            throw std::logic_error("ernie serve: invalid score policy");
        lanes_.at(lane).scores = traits.empty() ? 1U : traits.front();
        invalidate(lane);
    }
    void abort() { failed_ = true; }
    void close() noexcept {}

    std::uint32_t max_slot_window() const { return kVerifyRows; }
    std::uint32_t max_slot_window(std::uint32_t lane) const { return verify_room(state_.book().committed(lane)); }
    std::uint32_t max_mixed_rows() const { return state_.book().max_rows(); }
    serve::CohortVerifyWork mixed_slot_work() const {
        const auto rows = state_.book().planned_rows();
        return {.physical_rows = rows, .passes = 1U, .max_pass_rows = rows};
    }

    void stage_slot_rows(std::span<const session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                         std::span<std::uint32_t> top) {
        stage_slot_rows_with_score_readers(lanes, ids, top, {}, {}, {});
    }
    void stage_slot_rows_with_score_readers(std::span<const session::SlotRows> lanes, std::span<const std::uint32_t> ids,
                                           std::span<std::uint32_t> top, std::span<const std::uint8_t> readers,
                                           std::span<const std::span<const std::uint32_t>>, std::span<std::uint32_t>) {
        if ((!readers.empty() && readers.size() != lanes.size()) || top.size() != ids.size())
            throw std::invalid_argument("ernie serve: inconsistent verify score readers or output");
        reply_ready_ = false;
        groups_.clear();
        for (const auto& lane : lanes) {
            const bool read = !readers.empty() && readers[groups_.size()] != 0U;
            const auto need = read ? (lane.rows == 1U ? 1U : 2U) : 0U;
            groups_.push_back({lane, std::max(need, lanes_.at(lane.slot).scores)});
        }
        forward(groups_, ids, false, true);
        std::ranges::copy(reply_.ids, top.begin());
    }
    void commit_slot_rows(std::span<const session::SlotRows>, std::span<const std::uint32_t>,
                          std::span<const std::uint32_t> keep) {
        state_.commit(keep);
        for (std::size_t i = 0; i < keep.size(); ++i)
            if (keep[i] != groups_[i].extent.rows) groups_[i].scores = 0U;
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top) {
        extents_.clear();
        for (const auto lane : lanes) extents_.push_back({lane, 1U});
        stage_slot_rows(extents_, ids, top);
        keep_.assign(lanes.size(), 1U);
        commit_slot_rows(extents_, ids, keep_);
    }

    serve::PrefillGroupCapacity prefill_group_capacity() const {
        const serve::PrefillGroupCapacity capacity{
            .members = static_cast<std::uint32_t>(lanes_.size()), .rows = kMaxRows,
            .member_rows = kMaxRows, .windows = static_cast<std::uint32_t>(lanes_.size()),
            .local_rows = kMaxRows, .window_rows = kMaxRows, .rejected_class_mask = kMultiWindow,
            .burst_rows = kMaxRows};
        return opt_in_group_burst_ ? capacity.with_opt_in_burst(kMaxRows) : capacity;
    }
    std::uint32_t prefill_route_class(std::uint64_t rows) const {
        const auto window = prompt_window(settings_, rows);
        return rows <= window ? window : window | kMultiWindow;
    }
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> ids, bool first) {
        reply_ready_ = false;
        if (ids.empty()) throw std::invalid_argument("ernie serve: empty prompt");
        if (first) reset(lane, static_cast<std::uint32_t>(ids.size()));
        const auto start = state_.book().committed(lane);
        const auto window = prompt_window(settings_, start + ids.size());
        check_window(window);
        for (std::size_t at = 0; at < ids.size();) {
            const auto rows = std::min<std::size_t>(window - (start + at) % window, ids.size() - at);
            const bool final = at + rows == ids.size();
            groups_.assign(1U, ServeGroup{{lane, static_cast<std::uint32_t>(rows)}, final && lanes_[lane].scores});
            forward(groups_, ids.subspan(at, rows), true, final);
            at += rows;
        }
        return reply_.ids.at(0);
    }
    void prefill_group_first(std::span<const std::uint32_t> lanes,
                             std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> top) {
        reply_ready_ = false;
        groups_.clear();
        prompt_ids_.clear();
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto lane = lanes[i];
            const auto rows = static_cast<std::uint32_t>(prompts[i].size());
            if (rows > prompt_window(settings_, rows))
                throw std::logic_error("ernie serve: grouped prompt exceeds its native window");
            reset(lane, rows);
            groups_.push_back({{lane, rows}, lanes_[lane].scores != 0U});
            prompt_ids_.insert(prompt_ids_.end(), prompts[i].begin(), prompts[i].end());
        }
        forward(groups_, prompt_ids_, true, true);
        std::ranges::copy(reply_.ids, top.begin());
    }
    bool model_ready(std::uint32_t lane = 0U) const { return state_.draft_live(lane); }
    void set_live(std::uint32_t lane, bool live) {
        if (!live) state_.retire_draft(lane);
    }
    void release_slot(std::uint32_t lane) {
        invalidate(lane);
        if (!failed_) set_live(lane, false);
    }
    void propose(std::uint32_t lane, std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        auto& noise = lanes_.at(lane).noise;
        const auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        embeddings_.resize(width * (noise ? 2U : 1U));
        device_.read_embedding(anchor, std::span(embeddings_).first(width));
        if (noise) device_.read_embedding(dspark_declaration.noise_token, std::span(embeddings_).last(width));
        noise = false;
        out.resize(depth);
        state_.propose(lane, embeddings_, anchor, out);
    }
    // draft_lanes: true when propose_lanes drafts its lanes in shared passes (PairDraft::propose_round then asks it).
    [[nodiscard]] bool lanes_draft() const { return state_.lanes_draft(); }
    // The proposals of several lanes of one round: per lane the anchor row (and the noise row on its first proposal), as
    // propose() reads them, then one multi-lane draft.
    void propose_lanes(std::span<const LaneProposal> lanes) {
        const auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        std::size_t floats = 0;
        for (const auto& lane : lanes) floats += width * (lanes_.at(lane.lane).noise ? 2U : 1U);
        lane_embeddings_.resize(floats);
        drafting_.clear();
        floats = 0;
        for (const auto& lane : lanes) {
            auto& noise = lanes_.at(lane.lane).noise;
            const auto row = std::span(lane_embeddings_).subspan(floats, width * (noise ? 2U : 1U));
            device_.read_embedding(lane.anchor, row.first(width));
            if (noise) device_.read_embedding(dspark_declaration.noise_token, row.last(width));
            noise = false;
            lane.out->resize(lane.depth);
            drafting_.push_back({lane.lane, row, lane.anchor, 0U, std::span(*lane.out)});
            floats += row.size();
        }
        state_.propose_lanes(drafting_);
    }

    std::uint64_t resident_prefix_rows(std::uint32_t lane, std::span<const std::uint32_t> prompt,
                                       std::span<const std::uint32_t>) const noexcept {
        if (!resident_reuse_ || lane >= lanes_.size() || prompt.empty() || settings_.approximate_prefill()) return 0;
        return retained_prefix_rows(lanes_[lane].retained, prompt);
    }
    std::uint64_t restore_slot(std::uint32_t lane, std::span<const std::uint32_t> prompt) {
        const auto rows = static_cast<std::uint32_t>(resident_prefix_rows(lane, prompt, {}));
        lanes_.at(lane).retained.clear();
        invalidate(lane);
        if (rows != 0U) {
            state_.rewind(lane, rows);
            lanes_.at(lane).prompt_rows = rows;
        }
        return rows;
    }
    bool slot_state_supported() const { return !settings_.approximate_prefill(); }
    bool decode_rows_reusable() const { return slot_state_supported(); }
    // Generated rows starting with the first sparse position have a different
    // index policy from prompt rows. Replay them as prompt on a later turn.
    std::uint64_t lane_reuse_limit(std::uint32_t lane) const {
        return std::max(kDenseIndexRows, lanes_.at(lane).prompt_rows);
    }
    std::uint64_t restore_alignment() const { return kPoolRows; }
    session::RankState capture_slot_state(std::uint32_t lane, std::uint64_t committed,
                                          serve::CohortBackend::LaneStatePurpose purpose) {
        if (!slot_state_supported() || committed > state_.book().committed(lane) || committed < kPoolRows)
            throw std::runtime_error("ernie serve: state has no aligned prefix");
        const auto rows = static_cast<std::uint32_t>(committed - committed % kPoolRows);
        if (purpose == serve::CohortBackend::LaneStatePurpose::prompt && rows > lane_reuse_limit(lane))
            throw std::logic_error("ernie serve: prompt image includes sparse decode rows");
        auto snapshot = std::make_shared<ServeSnapshot>();
        snapshot->rows = rows;
        snapshot->reusable_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(rows, lane_reuse_limit(lane)));
        snapshot->image = device_.capture_image(lane, rows);
        const auto bytes = sizeof(ServeSnapshot) + snapshot->image.size();
        return {std::move(snapshot), bytes};
    }
    bool restore_slot_state(std::uint32_t lane, const session::RankState& state, std::uint64_t requested) {
        if (failed_ || !slot_state_supported() || !state.owner || requested == 0U ||
            requested > settings_.context || requested % kPoolRows != 0U) return false;
        const auto& snapshot = *std::static_pointer_cast<const ServeSnapshot>(state.owner);
        const auto rows = static_cast<std::uint32_t>(requested);
        if (rows > snapshot.rows || rows > snapshot.reusable_rows) return false;
        invalidate(lane);
        device_.restore_image(lane, snapshot.rows, rows, snapshot.image);
        state_.restored(lane, rows);
        lanes_.at(lane).prompt_rows = rows;
        lanes_.at(lane).retained.clear();
        return true;
    }
    void capture_slot(std::uint32_t lane, std::span<const std::uint32_t> ids) {
        if (!resident_reuse_ || settings_.approximate_prefill()) return;
        if (ids.size() > state_.book().committed(lane))
            throw std::logic_error("ernie serve: retained tokens past the slot frontier");
        if (const auto limit = lane_reuse_limit(lane); limit < ids.size()) ids = ids.first(static_cast<std::size_t>(limit));
        lanes_.at(lane).retained.assign(ids.begin(), ids.end());
    }

    std::string slot_state_layout() const {
        return std::string("ernie-kv-v2|") + kIndexPolicy + "|" + settings_.model + "|" + std::to_string(settings_.context) + "|local";
    }
    std::vector<std::uint8_t> encode_slot_state(const session::RankState& state) const {
        const auto& snapshot = *std::static_pointer_cast<const ServeSnapshot>(state.owner);
        if (snapshot.rows > snapshot.reusable_rows)
            throw std::logic_error("ernie serve: sparse decode rows cannot be exported as a prompt");
        session::state_image::Image image;
        image.layout = slot_state_layout();
        image.position = snapshot.rows;
        image.regions.push_back({"lead", snapshot.image});
        const auto bytes = session::state_image::encode(image);
        std::vector<std::uint8_t> encoded(bytes.size());
        std::memcpy(encoded.data(), bytes.data(), bytes.size());
        return encoded;
    }
    session::RankState decode_slot_state(std::vector<std::uint8_t> encoded) {
        auto image = session::state_image::decode(std::as_bytes(std::span(encoded)), slot_state_layout());
        if (image.position == 0U || image.position > settings_.context || image.position % kPoolRows != 0U ||
            !image.tokens.empty() || image.regions.size() != 1U)
            throw std::runtime_error("ernie serve: invalid cache image shape");
        const auto rows = static_cast<std::uint32_t>(image.position);
        if (image.regions[0].name != "lead" || image.regions[0].bytes.size() != device_.image_bytes(rows))
            throw std::runtime_error("ernie serve: invalid cache region shape");
        auto snapshot = std::make_shared<ServeSnapshot>();
        snapshot->rows = snapshot->reusable_rows = rows;
        snapshot->image = std::move(image.regions[0].bytes);
        const auto size = sizeof(ServeSnapshot) + snapshot->image.size();
        return {std::move(snapshot), size};
    }

private:
    static constexpr std::uint32_t kMultiWindow = 1U << 31U;

    void invalidate(std::uint32_t lane) {
        for (auto& group : groups_)
            if (group.extent.slot == lane) group.scores = 0U;
    }

    void reset(std::uint32_t lane, std::uint32_t rows) {
        if (failed_) throw std::runtime_error("ernie serve: cohort stopped");
        const bool model = settings_.draft_depth != 0U && (settings_.draft == "auto" || settings_.draft == dspark_declaration.id);
        auto& slot = lanes_.at(lane);
        slot.retained.clear();
        slot.prompt_rows = 0U;
        slot.noise = true;
        state_.reset(lane, model ? rows : 0U);
    }

    void forward(std::span<const ServeGroup> groups, std::span<const std::uint32_t> ids, bool prompt, bool final) {
        if (failed_) throw std::runtime_error("ernie serve: cohort stopped");
        reply_ready_ = false;
        const auto plan = state_.plan(groups, prompt);
        if (state_.book().planned_rows() != ids.size()) throw std::logic_error("ernie serve: inconsistent token rows");
        reply_.reset(groups.size());
        device_.local_groups(plan, groups, ids, prompt, final, reply_);
        state_.finish(prompt);
        reply_ready_ = final;
        if (prompt)
            for (const auto& group : plan) lanes_[group.slot].prompt_rows = group.pos0 + group.rows;
    }

    struct Lane {
        std::uint32_t scores = 1U, prompt_rows = 0U;
        bool noise = true;
        std::vector<std::uint32_t> retained;
    };
    Device& device_;
    Settings settings_;
    ServeState<Device> state_;
    std::vector<Lane> lanes_;
    std::vector<ServeGroup> groups_;
    std::vector<session::SlotRows> extents_;
    std::vector<std::uint32_t> prompt_ids_, keep_;
    std::vector<float> embeddings_, lane_embeddings_;
    std::vector<DraftLane> drafting_;
    ServeReply reply_;
    bool reply_ready_ = false;
    bool resident_reuse_;
    bool opt_in_group_burst_;
    bool failed_ = false;
};

}  // namespace strix::ernie::pair
