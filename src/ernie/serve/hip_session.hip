// Bind resident ERNIE pair lanes to the shared HTTP cohort. The lead and follower
// select the same lane before each wire operation and share weights and scratch.
#include "ernie/hip/dspark/ernie_dspark_binding.hpp"
#include "ernie/serve/session_service.hpp"
#include "strix/ernie/pair_speculation.hpp"
#include "strix/ernie/serve_slots.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/lane_overlap.hpp"
#include "strix/pair/link.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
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

// One node (--world 1): the resident rank holds all 43 layers and the head, owns its drafter binding, and serves the
// shared cohort through pair::LocalSlots (grouped rounds, per-slot KV). The layer pair below keeps its per-lane protocol.
struct LocalAssets {
    device::HipRank rank;
    device::DsparkBinding draft;
    pair::Settings settings;

    explicit LocalAssets(const Options& options)
        : rank(options.pair, {}, options.slots, true),
          draft(rank, options.pair.draft_depth == 0U ? std::string("off") : std::string(pair::draft_mode(options.pair))),
          settings(options.pair) {
        settings.draft = options.pair.draft_depth == 0U ? std::string("off") : std::string(pair::draft_mode(options.pair));
    }
};

// LocalAssets is the first base: constructed before and destroyed after the adapter that references it.
class LocalResident : private LocalAssets, public pair::LocalSlots<device::HipRank> {
public:
    explicit LocalResident(const Options& options)
        : LocalAssets(options),
          pair::LocalSlots<device::HipRank>(rank, settings, options.slots, draft.hooks(),
                                            options.prefix_reuse && !options.session_cli) {}
    [[nodiscard]] const std::string& mode() const { return settings.draft; }
    [[nodiscard]] double device_gib() { return double(rank.weights().device_bytes()) / 1073741824.0; }
};

SessionAssets load_local_service(const Options& options) {
    SessionAssets assets;
    const auto context = std::min(options.pair.context, pair::kContextMax);
    auto slots = std::make_unique<LocalResident>(options);
    auto* const resident = slots.get();
    using Backend = sv::FixedKvCohort<LocalResident>;
    auto backend = std::make_unique<Backend>(std::move(slots), context, pair::kServeRows, options.slots,
                                             Backend::PrefillPolicy{}, pair::kServeRows);
    backend->bind_lanes(std::make_unique<pair::PairDraft<LocalResident>>(*resident, resident->mode()));
    assets.leader.tokenizer = sv::load_ernie_tokenizer(tokenizer_path(options));
    assets.leader.backend = std::move(backend);
    assets.leader.config = pair::cohort_config(context, resident->mode(), options.pair.draft_depth);
    auto& config = assets.leader.config;
    config.prompt_group = sv::PrefillGroupPolicy::from_env([](const char* name) {
        const char* value = ::strix::envcfg::lookup_unrecorded(name);
        return value ? std::string(value) : std::string{};
    }, sv::PrefillGroupPolicy::Mode::automatic, pair::kMaxRows + 1U);
    if (config.prompt_group.groups() && options.slots > 1U)
        assets.leader.arrival_gather = std::chrono::milliseconds(2);
    if ((options.prefix_reuse || options.session_cache_mb != 0U) && !options.pair.decoded_tile) {
        auto& retention = assets.leader.retention;
        retention.identity = {options.pair.model, "exact", "ernie-kv-v1-local", 1U};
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
    explicit ResidentSlots(const Options& options)
        : rank_(options.pair, {}, options.slots),
          link_(::strix::pair::open_link(0U, "ERNIE", options.pair.port)),
          settings_(options.pair),
          mode_(settings_.draft_depth == 0U ? std::string("off") : std::string(pair::draft_mode(settings_))),
          lanes_(options.slots) {
        pair::agree_cohort(*link_, 0U, options.slots, settings_.context);
    }
    ~ResidentSlots() {
        if (!failed_) {
            try { pair::send_value(*link_, pair::CohortCommand{pair::CohortOp::done, 0U}); }
            catch (const std::exception&) {}  // the follower already left its loop
        }
    }

    [[nodiscard]] std::string_view mode() const { return mode_; }
    void allocate_slots(std::uint32_t slots) const {
        if (slots != lanes_.size()) throw std::logic_error("ernie serve: inconsistent slot plan");
    }
    [[nodiscard]] std::uint32_t max_slot_window() const { return pair::kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t lane) const {
        const auto& slot = lanes_.at(lane).slot;
        return slot ? slot->max_slot_window(lane) : pair::kVerifyRows;
    }
    [[nodiscard]] bool model_ready() const { return lanes_.front().slot && lanes_.front().slot->model_ready(); }
    [[nodiscard]] bool final_logits_supported() const { return true; }
    // Per-request score policy (--greedy-id-only): one trait word, 0 = ids only, 1 = full scores; none = full scores.
    void bind_slot(std::uint32_t lane, std::uint64_t, std::span<const std::uint32_t> traits) {
        if (traits.size() > 1U || (!traits.empty() && traits.front() > 1U))
            throw std::logic_error("ernie serve: invalid score policy");
        lanes_.at(lane).final_logits = traits.empty() || traits.front() != 0U;
    }
    [[nodiscard]] std::uint32_t logit_width() const { return static_cast<std::uint32_t>(draft_data::dims::vocab); }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        lanes_.at(score_lanes_.at(row)).slot.value().read_slot_logits(0U, out);
    }

    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool first) {
        if (failed_) throw std::runtime_error("ernie serve: pair link aborted");
        if (!first) throw std::logic_error("ernie serve: expected whole prompt");
        rank_.select_slot(lane);
        auto& entry = lanes_.at(lane);
        entry.request.window = pair::prompt_window(settings_, prompt.size());
        pair::check_window(entry.request.window);
        entry.request.chat = chats_++;
        entry.request.context = settings_.context;
        entry.request.max_tokens = settings_.context;
        entry.request.final_logits = entry.final_logits;
        entry.slot.emplace(rank_, *link_, entry.request,
                           lane == 0U && (mode_ == "auto" || mode_ == dspark_declaration.id), lane);
        score_lanes_.assign(1U, lane);
        return entry.slot->prefill_slot_first(lane, prompt, first);
    }
    void stage_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        rank_.select_slot(lane);
        score_lanes_.assign(1U, lane);
        lanes_.at(lane).slot.value().stage_slot_window(lane, ids, top);
    }
    void commit_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        rank_.select_slot(lane);
        lanes_.at(lane).slot.value().commit_slot_window(lane, ids, keep);
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                      std::span<std::uint32_t> top) {
        if (failed_) throw std::runtime_error("ernie serve: pair link aborted");
        score_lanes_.assign(lanes.begin(), lanes.end());
        // Shared two-stage lane overlap: rank 0 runs lane row+1 while rank 1 runs lane row (same rows and lane state
        // as one lane alone, so the ids are unchanged). STRIX_PAIR_LANE_OVERLAP=0 keeps the serial loop.
        const auto slot = [&](std::size_t row) -> Slot& {
            rank_.select_slot(lanes[row]);
            return lanes_.at(lanes[row]).slot.value();
        };
        (void)::strix::pair::overlap_two_stage_lanes(
            lanes.size(), [&](std::size_t row) { slot(row).issue_decode(ids.subspan(row, 1U)); },
            [&](std::size_t row) { slot(row).finish_decode(ids.subspan(row, 1U), top.subspan(row, 1U)); },
            [&](std::size_t row) { return lanes_.at(lanes[row]).slot.value().decode_overlappable(); }, lane_overlap_);
    }
    void release_slot(std::uint32_t lane) {
        auto& slot = lanes_.at(lane).slot;
        if (slot && !failed_) slot->release_slot(lane);
        slot.reset();
    }
    void set_live(bool live) {
        if (auto& slot = lanes_.front().slot) slot->set_live(live);
    }
    void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        lanes_.front().slot.value().propose(anchor, depth, out);
    }
    void abort() {
        if (failed_) return;
        failed_ = true;
        link_->abort("ernie serve cohort stopped");
    }

private:
    struct Lane {
        pair::LeadRequest request;
        std::optional<Slot> slot;
        bool final_logits = true;
    };

    Rank rank_;
    std::unique_ptr<Link> link_;
    pair::Settings settings_;
    std::string mode_;
    std::vector<Lane> lanes_;
    std::vector<std::uint32_t> score_lanes_;
    bool lane_overlap_ = envcfg::flag("STRIX_PAIR_LANE_OVERLAP", true);
    unsigned chats_ = 0;
    bool failed_ = false;
};

}  // namespace

SessionAssets load_hip_service(const Options& options, const TokenSamplerOptions&) {
    if (options.world == 1U) return load_local_service(options);
    SessionAssets assets;
    if (options.pair.rank == 1U) {
        assets.follow = [options] {
            device::HipRank rank(options.pair, {}, options.slots);
            device::DsparkBinding draft(rank, options.pair.draft_depth == 0U ? std::string("off")
                                                                             : std::string(pair::draft_mode(options.pair)));
            auto link = ::strix::pair::open_link(1U, "ERNIE", options.pair.port);
            pair::agree_cohort(*link, 1U, options.slots, options.pair.context);
            std::printf("ernie rank 1 ready layers [%u, %u) device GiB=%.2f\n", rank.first(), rank.last(),
                        double(rank.weights().device_bytes()) / 1073741824.0);
            std::fflush(stdout);
            std::uint64_t steps = 0;
            try {
                steps = pair::follow_cohort(rank, *link, options.slots, draft.hooks());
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
    auto slot = std::make_unique<ResidentSlots>(options);
    auto* const resident = slot.get();
    auto backend = std::make_unique<sv::FixedKvCohort<ResidentSlots>>(std::move(slot), context, pair::kVerifyRows,
        options.slots, sv::FixedKvCohort<ResidentSlots>::PrefillPolicy{}, std::max(pair::kVerifyRows, options.slots));
    backend->bind_lanes(std::make_unique<pair::PairDraft<ResidentSlots>>(*resident, resident->mode()));
    assets.leader.tokenizer = sv::load_ernie_tokenizer(tokenizer_path(options));
    assets.leader.backend = std::move(backend);
    assets.leader.config = pair::cohort_config(context, resident->mode(), options.pair.draft_depth);
    assets.leader.abort = [resident] { resident->abort(); };
    std::printf("ernie rank 0 ready context %u slots %u\n", context, options.slots);
    std::fflush(stdout);
    return assets;
}

}  // namespace strix::ernie::serve_engine
