// Bind resident ERNIE pair lanes to the shared HTTP cohort.
#include "ernie/hip/dspark/ernie_dspark_binding.hpp"
#include "ernie/hip/rot_lut_device.hpp"
#include "ernie/hip/tp_pair_link.hpp"
#include "ernie/serve/session_service.hpp"
#include "strix/ernie/pair_speculation.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/ernie/serve_slots.hpp"
#include "strix/ernie/tp_serve.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/lane_overlap.hpp"
#include "strix/pair/link.hpp"
#include "strix/serve/co_forward_policy.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::ernie::serve_engine {
namespace {

using Rank = device::HipRank;
using Link = ::strix::dist::Transport;
using Slot = pair::PairSlot<Rank, Link>;

// The tag of the bound rot-lut pack as both ranks agree it in the pair hello (pair::pair_arithmetic); empty: no pack.
[[nodiscard]] std::string_view rot_lut_tag(const rot_lut_family::Binding& pack) {
    return pack.enabled() ? std::string_view(pack.summary.tag) : std::string_view{};
}

// One node (--world 1): the resident rank holds all 43 layers and the head, owns its drafter binding, and serves the
// shared cohort through pair::LocalSlots (grouped rounds, per-slot KV).
struct LocalAssets {
    device::HipRank rank;
    device::RankRotLut rot_lut;  // the head stage of a bound pack (STRIX_ROT_LUT_PACK); empty otherwise
    device::DsparkBinding draft;
    pair::Settings settings;

    LocalAssets(const Options& options, const rot_lut_family::Binding& pack)
        : rank(options.pair, {}, options.slots, true), rot_lut(rank, pack, std::cerr),
          draft(rank, options.pair.draft_depth == 0U ? std::string("off") : std::string(pair::draft_mode(options.pair)),
                options.lane_speculation ? options.slots : 1U, options.draft_lanes),
          settings(options.pair) {
        settings.draft = options.pair.draft_depth == 0U ? std::string("off") : std::string(pair::draft_mode(options.pair));
    }
};

// LocalAssets is the first base: constructed before and destroyed after the adapter that references it.
class LocalResident : private LocalAssets, public pair::LocalSlots<device::HipRank> {
public:
    LocalResident(const Options& options, const rot_lut_family::Binding& pack, bool opt_in_burst)
        : LocalAssets(options, pack),
          pair::LocalSlots<device::HipRank>(rank, settings, options.slots, {},
                                            options.prefix_reuse && !options.session_cli, draft.slot_hooks(),
                                            opt_in_burst, draft.lane_hook()) {}
    [[nodiscard]] const std::string& mode() const { return settings.draft; }
    [[nodiscard]] double device_gib() { return double(rank.weights().device_bytes()) / 1073741824.0; }
};

SessionAssets load_local_service(const Options& options, const rot_lut_family::Binding& pack) {
    SessionAssets assets;
    assets.leader.rot_lut = rot_lut_status(options, rot_lut_family::pack_from_environment(), &pack);
    const auto context = std::min(options.pair.context, pair::kContextMax);
    const auto grouping = sv::PrefillGroupPolicy::from_process_env(sv::PrefillGroupPolicy::Mode::automatic,
        pair::kMaxRows + 1U);
    auto slots = std::make_unique<LocalResident>(options, pack, grouping.requested_grouping());
    auto* const resident = slots.get();
    using Backend = sv::FixedKvCohort<LocalResident>;
    const auto rows = pair::serve_verify_rows(options.slots);
    auto backend = std::make_unique<Backend>(std::move(slots), context, rows, options.slots);
    // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt rides the step where the lanes verify.
    const auto phase = sv::co_forward_phase_program(options.pair.product.profile, {});
    backend->set_phase_program(phase);
    sv::print_co_forward_receipt(stderr, "ernie", phase, backend->forward_prompt_rows().phase_programs);
    backend->bind_lanes(std::make_unique<pair::PairDraft<LocalResident>>(
        *resident, resident->mode(), options.lane_speculation ? options.slots : 1U,
        options.lane_speculation ? rows - options.slots : 0U));
    assets.leader.tokenizer = sv::load_ernie_tokenizer(tokenizer_path(options));
    assets.leader.backend = std::move(backend);
    assets.leader.config = pair::cohort_config(context, resident->mode(), options.pair.draft_depth,
                                               options.slots, options.lane_speculation);
    auto& config = assets.leader.config;
    config.prompt_group = grouping;
    (void)sv::bind_served_mixed_rounds(config, options.mixed_rounds, options.slots,
        options.pair.product.profile == profile::Name::standard, nullptr, "dspark-serial-proposal-executor");
    if (config.prompt_group.groups() && options.slots > 1U)
        assets.leader.arrival_gather = std::chrono::milliseconds(2);
    if ((options.prefix_reuse || options.session_cache_mb != 0U) && !options.pair.approximate_prefill()) {
        auto& retention = assets.leader.retention;
        retention.identity = local_state_identity(options, rot_lut_tag(pack));
        if (options.prefix_reuse && !options.session_cli) retention.resident = sv::CohortRetention::Resident::conversation;
        if (options.session_cache_mb != 0U) {
            retention.policy.completed_turns = true;
            retention.policy.max_bytes = std::uint64_t{options.session_cache_mb} << 20U;
            const auto bound = sizeof(pair::ServeSnapshot) + pair::kStateBytesPerRow * context;
            assets.leader.turn = [bound](const sv::GenerationJob& job) -> std::shared_ptr<const sv::CohortTurn> {
                const auto& name = job.session_id.empty() ? job.session : job.session_id;
                if (name.empty()) return {};
                return std::make_shared<sv::CohortTurn>(sv::CohortTurn{{name, "ernie-chat", "local", ""}, bound});
            };
        }
    }
    assets.leader.abort = [resident] { resident->abort(); };
    std::printf("ernie rank 0 ready world 1 context %u slots %u device GiB=%.2f\n", context, options.slots,
                resident->device_gib());
    std::fflush(stdout);
    return assets;
}

class ResidentSlots {
public:
    ResidentSlots(const Options& options, const rot_lut_family::Binding& pack)
        : rank_(options.pair, {}, options.slots),
          link_(::strix::pair::open_link(0U, "ERNIE", options.pair.port)),
          settings_(options.pair),
          mode_(settings_.draft_depth == 0U ? std::string("off") : std::string(pair::draft_mode(settings_))),
          lanes_(options.slots), payload_(*link_), round_(options.slots, settings_.context),
          grouped_(options.pair_decode_batch), drafted_rounds_(options.lane_speculation),
          prefix_resume_(prefix_cache_status(options).active),
          draft_lanes_(options.lane_speculation && options.draft_lanes),
          shapes_(pair::parse_decode_shape(options.pair_decode_shape).value(), kDecodeRowsInvariant) {
        if (drafted_rounds_) windows_.configure(options.slots, settings_.context, max_mixed_rows());
        pair::agree_cohort(*link_, 0U, options.slots, settings_.context, grouped_, drafted_rounds_,
                           pair::pair_arithmetic(settings_, rot_lut_tag(pack)), draft_lanes_, prefix_resume_);
    }
    ~ResidentSlots() {
        if (shapes_.mode() != pair::DecodeShapeMode::grouped)
            std::fprintf(stderr, "%s\n", shapes_.describe().c_str());
        if (!failed_) {
            try { pair::send_value(*link_, pair::CohortCommand{pair::CohortOp::done, 0U}); }
            catch (const std::exception&) {}  // the follower already left its loop
        }
    }

    [[nodiscard]] std::string_view mode() const { return mode_; }
    // False once a pair step failed and the link was aborted (any thread; the service reports it on /health).
    [[nodiscard]] bool healthy() const noexcept { return !failed_.load(std::memory_order_acquire); }
    void allocate_slots(std::uint32_t slots) const {
        if (slots != lanes_.size()) throw std::logic_error("ernie serve: inconsistent slot plan");
    }
    [[nodiscard]] std::uint32_t max_slot_window() const { return pair::kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t lane) const {
        const auto& slot = lanes_.at(lane).slot;
        return slot ? slot->max_slot_window(lane) : pair::kVerifyRows;
    }
    [[nodiscard]] bool model_ready(std::uint32_t lane) const {
        const auto& slot = lanes_.at(lane).slot;
        return slot && slot->model_ready();
    }
    [[nodiscard]] std::uint32_t max_mixed_rows() const {
        return drafted_rounds_ ? pair::serve_verify_rows(static_cast<std::uint32_t>(lanes_.size())) : 0U;
    }
    [[nodiscard]] bool mixed_slot_scores_supported() const { return drafted_rounds_; }
    [[nodiscard]] sv::CohortVerifyWork mixed_slot_work() const {
        const auto rows = windows_.planned_rows();
        return {.physical_rows = rows, .passes = 1U, .max_pass_rows = rows};
    }
    [[nodiscard]] bool final_logits_supported() const { return true; }
    // Per-request score policy: 0 = ids, 1 = final scores, 2 = sampled window scores.
    void bind_slot(std::uint32_t lane, std::uint64_t, std::span<const std::uint32_t> traits) {
        if (traits.size() > 1U || (!traits.empty() && traits.front() > 2U))
            throw std::logic_error("ernie serve: invalid score policy");
        auto& entry = lanes_.at(lane);
        if (entry.slot) throw std::logic_error("ernie pair: rebinding an open slot");
        entry.final_logits = traits.empty() || traits.front() != 0U;
        std::ranges::replace(score_lanes_, lane, kNoScore);
    }
    [[nodiscard]] std::uint32_t logit_width() const { return static_cast<std::uint32_t>(draft_data::dims::vocab); }
    [[nodiscard]] sv::CohortVerifyWork decode_slot_work() const { return decode_work_; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        read_slot_logits(score_lanes_.at(row), row, out);
    }
    void read_slot_logits(std::uint32_t lane, std::uint32_t row, std::span<float> out) const {
        if (failed_ || lane == kNoScore || score_lanes_.at(row) != lane || !lanes_.at(lane).final_logits)
            throw std::logic_error("ernie pair: no current scores for lane");
        lanes_.at(lane).slot.value().read_slot_logits(0U, out);
    }

    [[nodiscard]] static constexpr const char* prefill_group_refusal() noexcept {
        return Slot::prefill_group_refusal();
    }

    // first: the whole prompt from position 0. Not first: the prompt rows after the prefix restore_slot kept (prefix
    // reuse); both ranks rewind the lane to that prefix and only these rows run through the prompt pipeline.
    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool first) {
        if (failed_) throw std::runtime_error("ernie serve: pair link aborted");
        auto& entry = lanes_.at(lane);
        const auto base = std::exchange(entry.resume_rows, 0U);
        if (first == (base != 0U) || prompt.empty()) throw std::logic_error("ernie serve: expected whole prompt");
        rank_.select_slot(lane);
        entry.request.window = pair::prompt_window(settings_, prompt.size());
        pair::check_window(entry.request.window);
        entry.request.chat = chats_++;
        entry.request.context = settings_.context;
        entry.request.max_tokens = settings_.context;
        entry.request.final_logits = entry.final_logits;
        entry.slot.emplace(rank_, *link_, entry.request, drafts(lane), lane);
        score_lanes_.assign(1U, lane);
        if (base == 0U) return entry.slot->prefill_slot_first(lane, prompt, first);
        try {
            return entry.slot->resume_slot_first(prompt, base);
        } catch (...) {
            abort();  // a refused or failed resume leaves the follower out of step: stop the pair (reported on /health)
            throw;
        }
    }

    // ---- prefix reuse of the layer pair (--prefix-cache on, the shared lane home in resident conversation mode) ----
    // Both ranks keep each lane's attention rows after its request; the lead keeps the tokens of those rows (capture_slot)
    // and certifies the longest common prefix of a new prompt on that lane, cut to the compressor group (kPoolRows) and
    // leaving the last prompt row to the prefill. The follower checks every resume against its own record of the rows.
    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t lane, std::span<const std::uint32_t> prompt,
                                                     std::span<const std::uint32_t>) const noexcept {
        if (!prefix_resume_ || failed_.load(std::memory_order_acquire) || lane >= lanes_.size()) return 0U;
        const auto rows = pair::retained_prefix_rows(lanes_[lane].retained, prompt);
        return drafts(lane) ? pair::draft_preserving_rows(rows, prompt.size()) : rows;
    }
    std::uint64_t restore_slot(std::uint32_t lane, std::span<const std::uint32_t> prompt) {
        const auto rows = static_cast<std::uint32_t>(resident_prefix_rows(lane, prompt, {}));
        auto& entry = lanes_.at(lane);
        entry.retained.clear();  // the lane's rows past `rows` are overwritten by this request
        entry.resume_rows = rows;  // both ranks rewind in protocol order, at the suffix prefill
        return rows;
    }
    void capture_slot(std::uint32_t lane, std::span<const std::uint32_t> ids) {
        if (!prefix_resume_) return;
        auto& entry = lanes_.at(lane);
        const auto rows = entry.slot ? entry.slot->committed_rows() : 0U;
        if (ids.size() > rows) throw std::logic_error("ernie serve: retained tokens past the slot frontier");
        entry.retained.assign(ids.begin(), ids.end());
    }
    [[nodiscard]] std::uint64_t restore_alignment() const { return pair::kPoolRows; }
    void stage_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top,
                           bool read_scores = false) {
        rank_.select_slot(lane);
        score_lanes_.assign(1U, lane);
        lanes_.at(lane).slot.value().stage_slot_window(lane, ids, top, read_scores);
    }
    void read_slot_window_logits(std::uint32_t lane, std::uint32_t row, std::span<float> out) const {
        if (failed_ || std::ranges::find(score_lanes_, lane) == score_lanes_.end())
            throw std::logic_error("ernie pair: no current scores for lane");
        lanes_.at(lane).slot.value().read_slot_window_logits(lane, row, out);
    }
    void commit_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        rank_.select_slot(lane);
        lanes_.at(lane).slot.value().commit_slot_window(lane, ids, keep);
    }
    void stage_slot_rows(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                         std::span<std::uint32_t> top, bool = false) {
        if (failed_ || !drafted_rounds_) throw std::logic_error("ernie pair: grouped verify is unavailable");
        try {
            pair::lead_group_verify(rank_, *link_, payload_, windows_, groups, ids, top,
                                    [&](std::uint32_t lane) -> Slot& { return lanes_.at(lane).slot.value(); });
            score_lanes_.assign(ids.size(), kNoScore);
            for (const auto& group : windows_.pending())
                score_lanes_[group.row0 + group.rows - 1U] = group.slot;
        } catch (...) {
            abort();
            throw;
        }
    }
    void commit_slot_rows(std::span<const session::SlotRows>, std::span<const std::uint32_t>,
                          std::span<const std::uint32_t> keep) {
        if (failed_) return;
        try {
            pair::lead_group_commit(rank_, *link_, windows_, keep,
                                    [&](std::uint32_t lane) -> Slot& { return lanes_.at(lane).slot.value(); });
        } catch (...) {
            abort();
            throw;
        }
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top) {
        if (failed_) throw std::runtime_error("ernie serve: pair link aborted");
        score_lanes_.assign(lanes.begin(), lanes.end());
        const auto rows = static_cast<std::uint32_t>(lanes.size());
        if (grouped_ && rows > 1U) {
            // --pair-decode-shape: grouped (default) is the incumbent packed round; rotated / auto may send the step's
            // rows as two cohorts (shared rotation, strix/pair/lane_overlap.hpp). A wire error aborts the pair.
            try {
                const auto step = shapes_.decode(rank_, *link_, payload_, round_, lanes, ids, top,
                    [&](std::uint32_t lane) -> Slot& { return lanes_.at(lane).slot.value(); },
                    [&](std::uint32_t lane) { rank_.select_slot(lane); });
                decode_work_ = {.physical_rows = rows, .passes = step.passes, .max_pass_rows = step.max_pass_rows};
            } catch (...) {
                // Latch the failure before lane cleanup can send to a broken peer.
                abort();
                throw;
            }
            return;
        }
        const auto slot = [&](std::size_t row) -> Slot& {
            rank_.select_slot(lanes[row]);
            return lanes_.at(lanes[row]).slot.value();
        };
        const auto issue = [&](std::size_t row) { slot(row).issue_decode(ids.subspan(row, 1U)); };
        const auto finish = [&](std::size_t row) { slot(row).finish_decode(ids.subspan(row, 1U), top.subspan(row, 1U)); };
        const auto safe = [&](std::size_t row) { return lanes_.at(lanes[row]).slot.value().decode_overlappable(); };
        try {
            (void)::strix::pair::rotate_decode_lane_step(lanes.size(), issue, finish, safe, lane_overlap_);
        } catch (...) {
            abort();
            throw;
        }
        decode_work_ = {.physical_rows = rows, .passes = rows, .max_pass_rows = 1U};
    }
    void release_slot(std::uint32_t lane) {
        std::ranges::replace(score_lanes_, lane, kNoScore);
        auto& slot = lanes_.at(lane).slot;
        if (slot && !failed_) slot->release_slot(lane);
        slot.reset();
    }
    void set_live(std::uint32_t lane, bool live) {
        if (auto& slot = lanes_.at(lane).slot) slot->set_live(live);
    }
    void propose(std::uint32_t lane, std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        lanes_.at(lane).slot.value().propose(anchor, depth, out);
    }
    // draft_lanes: the round's lanes in one propose_round (rank 1 drafts them in shared passes).
    [[nodiscard]] bool lanes_draft() const { return draft_lanes_; }
    void propose_lanes(std::span<const pair::LaneProposal> lanes) {
        if (failed_) throw std::runtime_error("ernie serve: pair link aborted");
        if (!draft_lanes_) throw std::logic_error("ernie pair: draft_lanes was not negotiated");
        wire_.clear();
        embeddings_.clear();
        std::size_t rows = 0;
        for (const auto& lane : lanes) {
            wire_.push_back(lanes_.at(lane.lane).slot.value().stage_proposal(lane.anchor, lane.depth, embeddings_));
            rows += lane.depth;
        }
        proposed_.resize(rows);
        try {
            pair::lead_propose_round(*link_, std::span<const pair::ProposeLane>(wire_), std::span<const float>(embeddings_),
                                     std::span(proposed_));
        } catch (...) {
            abort();
            throw;
        }
        rows = 0;
        for (const auto& lane : lanes) {
            lane.out->assign(proposed_.begin() + static_cast<std::ptrdiff_t>(rows),
                             proposed_.begin() + static_cast<std::ptrdiff_t>(rows + lane.depth));
            rows += lane.depth;
        }
    }
    void abort() {
        if (failed_.exchange(true, std::memory_order_acq_rel)) return;
        link_->abort("ernie serve cohort stopped");
    }

private:
    // The lane's requests ask the follower for the model drafter.
    [[nodiscard]] bool drafts(std::uint32_t lane) const noexcept {
        return (lane == 0U || drafted_rounds_) && (mode_ == "auto" || mode_ == dspark_declaration.id);
    }
    struct Lane {
        pair::LeadRequest request;
        std::optional<Slot> slot;
        bool final_logits = true;
        std::vector<std::uint32_t> retained;  // tokens of the rows both ranks keep for this lane (prefix reuse)
        std::uint32_t resume_rows = 0U;       // rows restore_slot kept for the next prefill (0: a fresh prompt)
    };

    Rank rank_;
    std::unique_ptr<Link> link_;
    pair::Settings settings_;
    std::string mode_;
    std::vector<Lane> lanes_;
    static constexpr std::uint32_t kNoScore = UINT32_MAX;
    std::vector<std::uint32_t> score_lanes_;
    ::strix::pair::layers::CohortLayers payload_;
    ::strix::pair::layers::LayerDecodeRound round_;
    session::SlotBook windows_;
    sv::CohortVerifyWork decode_work_;
    bool grouped_, drafted_rounds_;
    bool prefix_resume_;  // prefix_cache_status(options).active: negotiated with the follower in agree_cohort
    bool draft_lanes_;
    std::vector<pair::ProposeLane> wire_;
    std::vector<float> embeddings_;
    std::vector<std::uint32_t> proposed_;
    bool lane_overlap_ = envcfg::flag("STRIX_PAIR_LANE_OVERLAP", true);
    // Binder contract for the cohort rotation: the rank's decode rows are batch invariant (a row's bits depend neither
    // on the other rows of the pass nor on their count; the device EXACT contract of the ERNIE rank). The ids
    // identity of grouped vs rotated rounds is the device check owed before rotation may become a default.
    static constexpr bool kDecodeRowsInvariant = true;
    pair::PairDecodeShapes shapes_;
    unsigned chats_ = 0;
    std::atomic<bool> failed_{false};  // owner thread writes, /health reads (healthy)
};

// The tensor-parallel pair behind HTTP (--pair-layout tensor): both ranks hold all 43 layers of one lane and join
// their halves (ernie/hip/tp_rank.hpp). Every request is the native TP request of the rank binary: the shared cohort
// and the drafter on rank 0 over the speculative pair round, tp_follow on rank 1 (strix/ernie/tp_serve.hpp). The pair
// rounds keep the whole head on both ranks, so greedy ids, final scores and sampled rows are all served.
[[nodiscard]] std::string tp_draft_mode(const Options& options) {
    return options.pair.draft_depth == 0U ? std::string("off") : std::string(pair::draft_mode(options.pair));
}

// The offer carries the pair arithmetic word (prompt program, resolved prefill tiles, rot-lut pack tag): the TP pair
// evaluates no rot-lut stage, but ranks that bound different packs still refuse the hello.
[[nodiscard]] pair::RankOptions tp_offer(const Options& options, const rot_lut_family::Binding& pack) {
    return {
        .layout = pair::RankLayout::tensor,
        .tensor_supported = true,
        .wide_prefill = envcfg::flag("STRIX_ERNIE_TP_PREFILL_WIDE", true),
        .channel = true,  // resolved from the opened link in TpPairRank
        .speculate = true,  // the pair round with a complete head, with or without a drafter
        .split_head = false,
        .context = options.pair.context,
        .prompt_program = pair::pair_arithmetic(options.pair, rot_lut_tag(pack)),
    };
}

void print_tp_ready(const Options& options, device::TpPairRank& tp, std::string_view draft) {
    auto& rank = tp.rank();
    if (!tp.transport_receipt().empty())
        std::printf("ernie rank %u tp transport: %s\n", options.pair.rank, tp.transport_receipt().c_str());
    std::printf("ernie rank %u ready layout tensor context %u slots 1 device GiB=%.2f experts=[%u,%u) route=%s draft=%s "
                "prefill=%s\n", options.pair.rank, options.pair.context,
                double(rank.weights().device_bytes()) / 1073741824.0, rank.kept_first(), rank.kept_end(),
                std::string(tp.route()).c_str(), std::string(draft).c_str(), tp.plan().wide_prefill ? "wide" : "small");
    std::fflush(stdout);
}

struct TpAssets {
    std::string draft_mode;
    device::TpPairRank tp;
    std::optional<device::RankDsparkBinding<device::TpRank>> draft;

    TpAssets(const Options& options, const rot_lut_family::Binding& pack)
        : draft_mode(tp_draft_mode(options)), tp(options.pair, tp_offer(options, pack), draft_mode != "off") {
        if (draft_mode != "off") draft.emplace(tp.rank(), draft_mode);
    }
};

// TpAssets is the first base: constructed before and destroyed after the slot provider that references it.
class TpResident : private TpAssets, public pair::TpServeSlots<device::TpRank, Link> {
public:
    TpResident(const Options& options, const rot_lut_family::Binding& pack)
        : TpAssets(options, pack),
          pair::TpServeSlots<device::TpRank, Link>(tp.rank(), tp.host(), tp.exchange(),
                                                    draft ? draft->hooks() : pair::FollowerDraft{}, draft_mode,
                                                    std::min(options.pair.context, pair::kContextMax), !tp.plan().split_head) {}
    [[nodiscard]] device::TpPairRank& pair_rank() { return tp; }
};

SessionAssets load_tp_service(const Options& options, const std::shared_ptr<const rot_lut_family::Binding>& pack) {
    SessionAssets assets;
    assets.leader.rot_lut = rot_lut_status(options, rot_lut_family::pack_from_environment(), pack.get());
    const auto context = std::min(options.pair.context, pair::kContextMax);
    if (options.pair.rank == 1U) {
        assets.follow = [options, context, pack] {
            device::TpPairRank tp(options.pair, tp_offer(options, *pack), false);
            print_tp_ready(options, tp, "follow");
            std::uint64_t requests = 0;
            try {
                requests = pair::tp_serve_follow(tp.rank(), tp.host(), tp.exchange(), context);
            } catch (...) {
                tp.host().abort("ernie tp follower stopped");
                throw;
            }
            std::printf("ernie rank 1 done requests=%llu\n", static_cast<unsigned long long>(requests));
            return 0;
        };
        return assets;
    }
    auto slots = std::make_unique<TpResident>(options, *pack);
    auto* const resident = slots.get();
    print_tp_ready(options, resident->pair_rank(), resident->mode());
    auto backend = std::make_unique<sv::FixedKvCohort<TpResident>>(std::move(slots), context, pair::kVerifyRows, 1U);
    backend->bind_lanes(std::make_unique<pair::PairDraft<TpResident>>(*resident, resident->mode()));
    assets.leader.tokenizer = sv::load_ernie_tokenizer(tokenizer_path(options));
    assets.leader.backend = std::move(backend);
    assets.leader.config = pair::cohort_config(context, resident->mode(), options.pair.draft_depth);
    assets.leader.config.prompt_group = sv::PrefillGroupPolicy::from_process_env(sv::PrefillGroupPolicy::Mode::automatic,
        pair::kMaxRows + 1U);
    (void)sv::bind_served_mixed_rounds(assets.leader.config, options.mixed_rounds, 1U,
        options.pair.product.profile == profile::Name::standard, nullptr, "dspark-serial-pair-proposal-executor");
    assets.leader.config.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
    assets.leader.abort = [resident] { resident->abort(); };
    assets.leader.healthy = [resident] { return resident->healthy(); };  // a failed TP step: /health reports failed
    return assets;
}

}  // namespace

SessionAssets load_hip_service(const Options& options, const TokenSamplerOptions&) {
    // STRIX_ROT_LUT_PACK (opt-in; unset: nothing is read): the pack is verified against this rank's checkpoint. The head
    // stage binds on the rank that owns the whole head (one node, or rank 1 of the layer pair); the other stage classes,
    // and every class on the tensor-parallel pair, are declined by name (strix/ernie/rot_lut.hpp).
    const auto pack = std::make_shared<const rot_lut_family::Binding>(
        bind_rot_lut_pack(options.pair.model, options.pair.product.profile, std::cerr));
    // The other shared multipliers (paged KV, burst gear, paged lookup) have no binding here: refused or recorded.
    require_unbound_levers(options.pair.product.profile, std::cerr);
    if (options.world == 1U) return load_local_service(options, *pack);
    if (options.tensor_pair) {
        device::decline_rot_lut_route(*pack, "the tensor-parallel pair has no rot-lut stage form", std::cerr);
        return load_tp_service(options, pack);
    }
    SessionAssets assets;
    assets.leader.rot_lut = rot_lut_status(options, rot_lut_family::pack_from_environment(), pack.get());
    if (options.pair.rank == 1U) {
        assets.follow = [options, pack] {
            device::HipRank rank(options.pair, {}, options.slots);
            const device::RankRotLut rot_lut(rank, *pack, std::cerr);
            const bool draft_lanes = options.lane_speculation && options.draft_lanes;
            device::DsparkBinding draft(rank, options.pair.draft_depth == 0U ? std::string("off")
                                                                             : std::string(pair::draft_mode(options.pair)),
                                        options.lane_speculation ? options.slots : 1U, draft_lanes);
            auto link = ::strix::pair::open_link(1U, "ERNIE", options.pair.port);
            const bool prefix_resume = prefix_cache_status(options).active;
            pair::agree_cohort(*link, 1U, options.slots, options.pair.context,
                               options.pair_decode_batch, options.lane_speculation,
                               pair::pair_arithmetic(options.pair, rot_lut_tag(*pack)), draft_lanes, prefix_resume);
            std::printf("ernie rank 1 ready layers [%u, %u) device GiB=%.2f\n", rank.first(), rank.last(),
                        double(rank.weights().device_bytes()) / 1073741824.0);
            std::fflush(stdout);
            std::uint64_t steps = 0;
            try {
                const auto slot_drafts = draft.slot_hooks();
                // The lane hook is empty when the drafter has no lane pass (no DSpark weights): a propose_round is
                // then served lane by lane through the slot hooks, with the same ids.
                auto lane_hook = draft.lane_hook();
                if (draft_lanes && !lane_hook)
                    lane_hook = [&slot_drafts](std::span<const pair::DraftLane> lanes) {
                        for (const auto& lane : lanes)
                            slot_drafts.at(lane.lane).propose(lane.embedding, lane.anchor, lane.position, lane.ids);
                    };
                steps = pair::follow_cohort(rank, *link, options.slots, {}, options.pair.context,
                                            options.pair_decode_batch, options.lane_speculation, slot_drafts,
                                            draft_lanes ? lane_hook : pair::FollowerDraftLanes{}, prefix_resume);
            } catch (...) {
                link->abort("ernie follower cohort stopped");
                throw;
            }
            std::printf("ernie rank 1 done steps=%llu\n", static_cast<unsigned long long>(steps));
            return 0;
        };
        return assets;
    }
    const auto context = std::min(options.pair.context, pair::kContextMax);
    auto slot = std::make_unique<ResidentSlots>(options, *pack);
    auto* const resident = slot.get();
    const auto rows = options.lane_speculation ? pair::serve_verify_rows(options.slots) : pair::kVerifyRows;
    auto backend = std::make_unique<sv::FixedKvCohort<ResidentSlots>>(std::move(slot), context, rows,
        options.slots, sv::FixedKvCohort<ResidentSlots>::PrefillPolicy{}, std::max(rows, options.slots));
    // Co-forward (STRIX_SERVE_CO_FORWARD=1, FAST / TURBO): a later prompt rides the step where the lanes verify.
    const auto phase = sv::co_forward_phase_program(options.pair.product.profile, {});
    backend->set_phase_program(phase);
    sv::print_co_forward_receipt(stderr, "ernie", phase, backend->forward_prompt_rows().phase_programs);
    backend->bind_lanes(std::make_unique<pair::PairDraft<ResidentSlots>>(
        *resident, resident->mode(), options.lane_speculation ? options.slots : 1U,
        options.lane_speculation ? rows - options.slots : 0U));
    assets.leader.tokenizer = sv::load_ernie_tokenizer(tokenizer_path(options));
    assets.leader.backend = std::move(backend);
    assets.leader.config = pair::cohort_config(context, resident->mode(), options.pair.draft_depth,
                                               options.slots, options.lane_speculation);
    assets.leader.config.prompt_group = sv::PrefillGroupPolicy::from_process_env(sv::PrefillGroupPolicy::Mode::automatic,
        pair::kMaxRows + 1U);
    (void)sv::bind_served_mixed_rounds(assets.leader.config, options.mixed_rounds, options.slots,
        options.pair.product.profile == profile::Name::standard, nullptr, "dspark-serial-pair-proposal-executor");
    assets.leader.config.trace_steps = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
    if (options.pair_decode_batch) assets.leader.arrival_gather = sv::CohortSessionHooks::kArrivalGather;
    if (prefix_cache_status(options).active) {
        // The shared lane home in resident conversation mode: a lane's next request restores the rows both ranks kept.
        auto& retention = assets.leader.retention;
        retention.identity = {options.pair.model, "exact", "ernie-kv-v1-pair", 1U};
        retention.resident = sv::CohortRetention::Resident::conversation;
    }
    assets.leader.abort = [resident] { resident->abort(); };
    assets.leader.healthy = [resident] { return resident->healthy(); };
    std::printf("ernie rank 0 ready context %u slots %u\n", context, options.slots);
    std::fflush(stdout);
    return assets;
}

}  // namespace strix::ernie::serve_engine
