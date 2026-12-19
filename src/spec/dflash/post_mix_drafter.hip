// The one instantiation of the resident block drafter over a post-mix tap target
// (strix/spec/dflash/post_mix_drafter.hpp). Every kernel here is a shared drafter kernel; the target adapter lends
// its tables in their checkpoint layout and the committed tap plane. Home: shared (src/spec/dflash).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/spec/dflash/post_mix_drafter.hpp"

#include "spec/dflash/post_mix_target.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix::spec::dflash {

namespace {

using Stream = device_ops::gpu::Stream;

[[nodiscard]] Stream native(void* stream) noexcept { return static_cast<Stream>(stream); }

// The optional forms of the resident drafter this adapter binds (dflash_resident.hpp selects each by its signature,
// so a drifted signature would silently bind the incumbent form): the in-place embedding table, the shortlist plane
// and the width planner policy.
static_assert(requires(PostMixTarget& target) { { target.embed_rows() } -> std::convertible_to<row_ops::TableRows>; });
static_assert(requires(PostMixTarget& target, std::span<const shortlist::TailUpdate> updates, const float* rows,
                       float* logits) {
    { target.shortlist_geometry() } -> std::convertible_to<shortlist::Geometry>;
    { target.shortlist_pressure() } -> std::convertible_to<shortlist::PressureConfig>;
    { target.shortlist_plane_bind() } -> std::convertible_to<bool>;
    target.shortlist_plane_update(updates);
    target.head_shortlist(rows, 1U, logits);
});
static_assert(requires(const PostMixTarget& target) {
    { target.width_planner_policy() } -> std::convertible_to<std::optional<WidthPlannerConfig>>;
});
// The draft-pass graph binding (try_graph, GraphRoute::draft); graph_context_rows() 0 keeps every pass eager.
static_assert(requires(const PostMixTarget& target) {
    { target.graph_context_rows() } -> std::convertible_to<unsigned>;
    { target.graph_identity() } -> std::convertible_to<std::uint64_t>;
});

// A lent table of the binding as the drafter reads it. Throws on a type or a width the drafter does not read.
[[nodiscard]] row_ops::TableRows table(const std::uint8_t* bytes, std::uint32_t rows, std::uint32_t width,
                                       std::uint32_t ggml_type, const char* what) {
    row_ops::TableRows out{bytes, rows, width, row_ops::TableFormat::q8_0};
    if (!row_ops::table_format_of_ggml(ggml_type, out.format) || !out.valid())
        throw std::invalid_argument(std::string("post-mix drafter: ") + what + " is not a resident table of a layout "
                                    "the drafter reads in place (Q8_0, Q5_1, Q4_K, Q6_K, BF16, F16, F32)");
    return out;
}

// The switch lookup the resident drafter resolves its levers through: the process environment, with the model's
// shortlist default supplied while STRIX_DFLASH_SHORTLIST_HEAD is unset.
[[nodiscard]] profile::Lookup lever_lookup(const PostMixDrafterBinding& b) {
    const bool tiered = b.tier == profile::Name::fast || b.tier == profile::Name::turbo;
    auto geometry = b.shortlist;
    geometry.vocab = b.vocab;
    const bool by_default = b.shortlist_default && tiered && geometry.valid() && b.pressure.window != 0U &&
                            b.pressure.window_miss_trigger != 0U;
    // b.tier is FAST or TURBO whenever by_default holds, so the shared rule adds nothing to this binding's own.
    return profile::drafter::with_shortlist_default(
        [](const char* key) { return profile::environment(profile::Lookup{}, key); }, b.tier, by_default);
}

// Draft-pass graph replay over this target (PostMixTarget::graph_context_rows / graph_identity, GraphRoute::draft) is
// on by default, through the rule the drafter's own graph path resolves for every other target: unset or
// STRIX_DFLASH_GRAPH=1 admits it while forward graphs are enabled (STRIX_SERVE_FORWARD_GRAPHS); STRIX_DFLASH_GRAPH=0
// keeps every pass eager (the incumbent), and --no-graph publishes that 0.
[[nodiscard]] bool draft_graph_requested() {
    return serve::resolve_forward_graph_opt_in("STRIX_DFLASH_GRAPH");
}

// STRIX_DFLASH_TAP_DEVICE_SYNC=1 restores the incumbent tap order for A/B: a device-wide completion before every commit
// and a failure-word readback on every health check. Off (default): the drafter's stream waits for each producer
// stream's queued taps with an event, and the word is read back only after a new tap. Neither changes a value.
[[nodiscard]] bool tap_device_sync() {
    static const bool on = env_flag_default_off("STRIX_DFLASH_TAP_DEVICE_SYNC");
    return on;
}

// The drafter's config against the target it is bound to, before any device memory is taken.
[[nodiscard]] Config admitted_config(const PostMixDrafterBinding& b) {
    const auto asset_config = open_asset(b.directory).config;
    if (b.hidden == 0U || b.streams == 0U || b.target_layers == 0U || b.vocab == 0U || b.max_positions == 0U)
        throw std::invalid_argument("post-mix drafter: unset target facts");
    if (asset_config.hidden != b.hidden || asset_config.vocab != b.vocab)
        throw std::invalid_argument("post-mix drafter: the drafter's hidden width or vocabulary is not the target's");
    if (asset_config.mask_token >= b.embed_rows)
        throw std::invalid_argument("post-mix drafter: the mask token has no row in the target's embedding");
    // A capture id names a layer whose post-mix row is taken: it must be one of the target's layers.
    for (const auto layer : asset_config.target_layers)
        if (layer >= b.target_layers)
            throw std::invalid_argument("post-mix drafter: a capture id is outside the target's layers");
    return asset_config;
}

[[nodiscard]] std::shared_ptr<PostMixState> make_state(const PostMixDrafterBinding& b, const Config& config) {
    PostMixFacts facts;
    facts.hidden = b.hidden;
    facts.streams = b.streams;
    facts.target_layers = b.target_layers;
    facts.vocab = b.vocab;
    facts.tap_layers.assign(config.target_layers.begin(), config.target_layers.end());
    facts.point = b.tap_point;
    facts.max_positions = b.max_positions;
    // A draft reads the plane rows of the drafter's sliding context (window 0: every committed row).
    facts.window = config.window;
    facts.tap_batch = b.schedule.use_batch();
    if (b.schedule.use_ring()) facts.tap_ring = post_mix_tap_ring(b.max_positions, config.window, config.block);
    facts.shortlist = b.shortlist;
    facts.shortlist.vocab = b.vocab;
    facts.pressure = b.pressure;
    facts.projector = b.projector;
    facts.head = b.head;
    facts.width_planner = b.width_planner;
    facts.draft_graph = draft_graph_requested();
    auto state = std::make_shared<PostMixState>(std::move(facts), native(b.stream));
    const auto embed = table(b.embed, b.embed_rows, b.hidden, b.embed_ggml_type, "the token embedding");
    const auto head = b.head != nullptr && b.head_table == nullptr
        ? row_ops::TableRows{}
        : table(b.head_table, b.vocab, b.hidden, b.head_ggml_type, "the output head");
    state->bind_tables(embed, head);
    return state;
}

}  // namespace

std::uint64_t post_mix_table_bytes(std::uint32_t ggml_type, std::uint32_t rows, std::uint32_t width) noexcept {
    row_ops::TableFormat format{};
    if (!row_ops::table_format_of_ggml(ggml_type, format) || rows == 0U || width == 0U ||
        width % row_ops::TableRows::block_values(format) != 0U)
        return 0U;
    return row_ops::TableRows::byte_size(format, rows, width);
}
const char* post_mix_table_name(std::uint32_t ggml_type) noexcept {
    row_ops::TableFormat format{};
    return row_ops::table_format_of_ggml(ggml_type, format) ? row_ops::table_format_name(format) : "unsupported";
}

// The drafter operations of the speculation arm (spec::dflash::BlockProposalController).
struct ExactPath {
    const float* edges;
    const unsigned* ids;
    unsigned rows, k, vocabulary;
    double temperature;
    std::uint64_t key, first;
    ExactSelectorRow* reply;

    __device__ void operator()(std::size_t) const {
        if (!sample_selector_path(edges, ids, rows, k, vocabulary, temperature, key, first, reply))
            reply[0].count = 0;
    }
};

struct SpeculationOps {
    PostMixDrafter::Impl* self = nullptr;
    bool sampling(double temperature, std::uint64_t key);
    bool sampled() const;
    BlockProposal draft_exact(unsigned count, std::uint64_t first);
    void begin_sequence() noexcept;
    [[nodiscard]] bool commit_through(std::uint64_t end);
    [[nodiscard]] std::string closed() const;
    void restart(std::uint32_t anchor, std::uint64_t position);
    void draft(std::uint32_t depth, std::vector<std::uint32_t>& out, DraftSurvivalCalibration* feedback);
    void accept(std::span<const std::uint32_t> emitted);
    [[nodiscard]] std::uint32_t max_depth() const;
    void committed_ids(std::uint64_t position, std::span<const std::uint32_t> ids);
    void round(const spec::BlockCycle& cycle, double cycle_ms);
};

// Rounds of the width planner on the speculation arm.
struct WidthStats {
    std::uint64_t planned = 0U;       // rounds the planner priced (its cost model held a measured launch)
    std::uint64_t uncalibrated = 0U;  // rounds before the first measured launch
    std::uint64_t would_cut = 0U, rows_cut = 0U;  // planned rounds the plan shortens / proposals it removes
    std::uint64_t applied = 0U;       // rounds the cut was applied (width_cut)
};

struct PostMixDrafter::Impl {
    // The adaptive width of the speculation arm: the model's gears on this route when the planner policy is bound.
    [[nodiscard]] static BlockAdaptation adaptation_of(const PostMixDrafterBinding& b, const Config& config) {
        BlockAdaptation out;
        out.enabled = b.width_adapt;
        if (b.width_adapt && b.width_planner) {
            out.burst = b.width_planner->burst;
            out.survival_feedback = b.schedule.use_feedback() && b.width_cut;
            out.max_block = b.width_planner->block;
            out.carry = b.pass_carry;
            if (out.carry)
                out.pass_max_block = std::min(config.block, b.pass_max_block != 0U ? b.pass_max_block : config.block);
        }
        return out;
    }
    explicit Impl(const PostMixDrafterBinding& b)
        : config(admitted_config(b)), state(make_state(b, config)),
          drafter(PostMixTarget{state}, b.directory, b.tier, {}, 1U, 0U, 0U, lever_lookup(b)),
          shadow(config.block - 1U), width_cut(b.width_cut), adaptation(adaptation_of(b, config)), schedule(b.schedule),
          head_name(b.head != nullptr ? std::string(b.head->identity())
                                      : std::string(post_mix_table_name(b.head_ggml_type)) + "-in-place") {
        if (b.parallel) {
            if (b.width_cut || b.width_adapt)
                throw std::invalid_argument("parallel draft requires a common fixed-width policy");
            drafter.bind_parallel_drafter(*b.parallel);
        }
    }

    // The plane the drafter projected its context from is the plane it would read now: the sequence was not
    // restarted or rewound under it, so a new anchor continues the projection instead of rebuilding it.
    [[nodiscard]] bool context_holds(std::uint64_t position) const noexcept {
        return started && state->generation() == generation && drafter.projected_tap_frontier() <= position;
    }
    void start(std::uint32_t anchor, std::uint64_t position) {
        if (!context_holds(position)) drafter.restart_sequence();
        drafter.start(anchor, static_cast<std::uint32_t>(position));
        generation = state->generation();
        started = true;
    }

    Config config;
    std::shared_ptr<PostMixState> state;
    Resident<PostMixTarget> drafter;
    PostMixShadow shadow;
    bool started = false;
    std::uint64_t generation = 0U;   // the plane generation the drafter's context was projected under
    std::uint64_t unserved_at = 0U;  // the frontier of the last refused commit (SpeculationOps::closed)
    std::uint64_t fed_end = 0U;      // the frontier the shortlist head's feed has reached
    bool fed = false;
    bool width_cut = false;
    BlockAdaptation adaptation;      // block_proposer(): the controller's adaptive width
    profile::drafter::PostMixSchedule schedule;
    double draft_ms = 0.0;           // wall of the last draft (enqueue + id read), for the planner's cost model
    WidthStats width;
    std::string head_name;
    std::vector<std::uint32_t> none;
    std::optional<device_ops::gpu::Buffer<ExactSelectorRow>> exact_reply;
    std::optional<ExactBlockWindow> exact_window;
    double temperature = 0;
    std::uint64_t key = 0;
    std::shared_ptr<BlockProposalController<SpeculationOps>> speculation;
};

void SpeculationOps::begin_sequence() noexcept {
    self->state->begin_sequence();
    self->exact_window.reset();
    self->started = false;
    self->fed = false;
    if (self->adaptation.survival_feedback && self->drafter.width_planner_bound())
        self->drafter.width_planner().reset_lane(0U);
}

// Taps arrive on the target's producer streams (serial rows, verify windows, prompt blocks); the drafter reads the
// plane on its own stream. healthy() orders the drafter's stream after every producer's queued taps (a device-side
// event wait, no device-wide drain) and reads the failure word only when a tap was stored since its last read, so
// every tap of a committed row precedes the read and a non-finite tap still closes the plane before a draft.
// The plane's capacity (PostMixDrafterBinding::max_positions, 32-bit) bounds every committed position.
bool SpeculationOps::commit_through(std::uint64_t end) {
    auto& state = *self->state;
    self->unserved_at = end;
    const bool drain = tap_device_sync();
    if (drain) device_ops::check(hipDeviceSynchronize(), "post-mix drafter: tap completion");
    return state.commit_through(end) && state.healthy(drain) && state.serves(end);
}
std::string SpeculationOps::closed() const { return self->state->unserved(self->unserved_at); }
void SpeculationOps::restart(std::uint32_t anchor, std::uint64_t position) {
    if (position > UINT32_MAX) throw std::invalid_argument("post-mix drafter: the position exceeds the drafter's range");
    self->start(anchor, position);
    // The anchor is the lane's last committed id: report it unless a committed cycle already did.
    if (!self->fed || self->fed_end != position) {
        const std::array<std::uint32_t, 1> id{anchor};
        self->drafter.observe_committed_tokens(0U, id);
        self->fed = true;
        self->fed_end = position;
    }
}
bool SpeculationOps::sampling(double temperature, std::uint64_t key) {
    if (self->temperature != temperature || self->key != key) self->exact_window.reset();
    self->temperature = temperature;
    self->key = key;
    return true;
}

bool SpeculationOps::sampled() const { return self->temperature > 0; }

BlockProposal SpeculationOps::draft_exact(unsigned count, std::uint64_t first) {
    std::vector<unsigned> picks;
    self->drafter.draft(self->none, count, picks);
    if (picks.empty()) return {};
    if (picks.size() > count) throw std::logic_error("oversized solo draft");
    if (!self->exact_reply) self->exact_reply.emplace(max_depth());
    std::vector<ExactSelectorRow> rows(picks.size());
    self->drafter.select_solo([&](const float* edges, const unsigned* ids, unsigned k, unsigned vocab, Stream stream) {
        auto* reply = self->exact_reply->data();
        device_ops::transform<true>(1U, ExactPath{edges, ids, static_cast<unsigned>(rows.size()), k, vocab,
            self->temperature, self->key, first, reply}, stream, "exact solo proposal");
        device_ops::gpu::copy(rows.data(), reply, rows.size() * sizeof(ExactSelectorRow),
                              device_ops::gpu::device_to_host, stream);
        device_ops::gpu::synchronize(stream);
    });
    if (!self->exact_window) self->exact_window.emplace(self->temperature);
    // Relative prices independent of launch timing. One full block adds one pass of work.
    return self->exact_window->plan(rows, first, 1.0, 1.0 / self->config.block);
}

void SpeculationOps::draft(std::uint32_t depth, std::vector<std::uint32_t>& out, DraftSurvivalCalibration* feedback) {
    const auto begin = std::chrono::steady_clock::now();
    self->drafter.draft(self->none, depth, out);
    self->draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    if (!self->drafter.width_planner_bound() || out.empty()) return;
    // The verify width of this round from the pass's own selector probabilities. The plan is priced only once the
    // cost model holds a measured verify launch; until then every drafted row is proposed.
    auto& planner = self->drafter.width_planner();
    planner.observe_draft_ms(self->draft_ms);
    if (!planner.optimizer().cost_model().calibrated()) {
        ++self->width.uncalibrated;
        // The first pass has no measured verify cost yet. Collect the selector forecast without cutting it.
        if (feedback) (void)self->drafter.solo_width_plan(feedback);
        return;
    }
    const auto plan = self->drafter.solo_width_plan(feedback);
    ++self->width.planned;
    // At least one proposal: a round without one is left to the owner's drafts and costs the drafter its step.
    const auto keep = std::max<std::size_t>(1U, std::min<std::size_t>(plan.width.draft_count, out.size()));
    // The plan prices one verify launch of the route, so it never keeps more than the route's widest window. A pass
    // that drafted past that window (the pass carry of block_proposal.hpp) is cut only when the plan shortens the
    // window itself; a plan that keeps the whole window leaves the ids past it to the controller.
    const std::size_t window = planner.config().solo_verify_rows - 1U;
    if (keep >= std::min(out.size(), std::max<std::size_t>(window, 1U))) return;
    ++self->width.would_cut;
    self->width.rows_cut += out.size() - keep;
    if (!self->width_cut) return;
    ++self->width.applied;
    out.resize(keep);
}
void SpeculationOps::accept(std::span<const std::uint32_t> emitted) { self->drafter.accept(emitted); }
std::uint32_t SpeculationOps::max_depth() const { return self->config.block - 1U; }
// The shortlist head follows the committed stream: every cycle's ids, this source's or not.
void SpeculationOps::committed_ids(std::uint64_t position, std::span<const std::uint32_t> ids) {
    self->drafter.observe_committed_tokens(0U, ids);
    self->fed = true;
    self->fed_end = position + ids.size();
}
void SpeculationOps::round(const spec::BlockCycle& cycle, double cycle_ms) {
    if (sampled() && self->exact_window) {
        self->exact_window->observe(cycle.verified, cycle.accepted);
        return;
    }
    if (!self->drafter.width_planner_bound()) return;
    auto& planner = self->drafter.width_planner();
    const auto position = static_cast<std::uint32_t>(std::min<std::uint64_t>(cycle.position, UINT32_MAX));
    planner.observe_verify_ms(1U + cycle.verified, position, cycle_ms);
    (void)planner.observe_round(0U, static_cast<std::uint32_t>(std::max<std::size_t>(cycle.emitted.size(), 1U)));
}

PostMixDrafter::PostMixDrafter(const PostMixDrafterBinding& binding) : impl_(std::make_unique<Impl>(binding)) {}
PostMixDrafter::~PostMixDrafter() = default;

const Config& PostMixDrafter::config() const noexcept { return impl_->config; }
bool PostMixDrafter::taps(std::uint32_t layer) const noexcept { return impl_->state->taps(layer); }
spec::TargetTapPoint PostMixDrafter::tap_point() const noexcept { return impl_->state->contract().point; }

void PostMixDrafter::capture(std::uint32_t layer, const void* mixed, unsigned element_bytes, std::uint64_t position,
                             void* producer) {
    impl_->state->capture(layer, mixed, element_bytes, position, native(producer));
}

void PostMixDrafter::commit(std::uint64_t position) { impl_->state->commit(position); }

void PostMixDrafter::capture_step_row(const PostMixTapRow& row) { impl_->state->capture_step_row(row); }
void PostMixDrafter::finish_step() { impl_->state->finish_step(); }

bool PostMixDrafter::commit_through(std::uint64_t end) {
    auto& state = *impl_->state;
    // Forward only: a target that resumed below the frontier taps the resumed row, which rewinds the plane.
    if (end <= state.committed()) return state.closed().empty();
    // The rows were written on the target's producer streams: the drafter's stream waits for them (event order).
    if (tap_device_sync()) device_ops::check(hipDeviceSynchronize(), "post-mix drafter: tap completion");
    else state.order_producers();
    return state.commit_through(end);
}

std::uint32_t PostMixDrafter::context_rows() const noexcept { return impl_->state->facts().window; }
bool PostMixDrafter::tap_tail() const noexcept { return impl_->schedule.use_tail() && context_rows() != 0U; }

void PostMixDrafter::context_tokens(std::span<const std::uint32_t> ids) {
    if (!ids.empty()) impl_->drafter.observe_prompt_tokens(0U, ids);
}

void PostMixDrafter::observe(std::uint32_t token, std::uint64_t position, bool generated) {
    auto& self = *impl_;
    if (self.speculation) throw std::logic_error("post-mix drafter: the speculation arm owns this drafter");
    auto& stats = self.shadow.stats();
    // The shortlist head follows the token stream: supplied ids are context, generated ids are committed ids.
    {
        const std::array<std::uint32_t, 1> id{token};
        if (generated) self.drafter.observe_committed_tokens(0U, id);
        else self.drafter.observe_prompt_tokens(0U, id);
    }
    // A draft reads the plane rows of its context below this position: committed with their taps, finite. A plane
    // that does not serve the anchor yet (its held rows do not cover the drafter's context, or it is closed until the
    // next sequence) drops the open round; the rounds resume at the first anchor it serves.
    const bool round = generated || self.shadow.open();
    if (round && (!self.state->healthy(tap_device_sync()) || !self.state->serves(position))) {
        if (!self.state->closed().empty()) {
            stats.closed = self.state->closed();
        } else {
            ++stats.waited;
            stats.waiting = self.state->unserved(position);
        }
        self.shadow.drop();
        return;
    }
    self.shadow.observe(token, position, generated,
        [&](std::uint32_t anchor, std::uint64_t at, std::uint32_t depth, std::vector<std::uint32_t>& out) {
            if (at > UINT32_MAX) throw std::invalid_argument("post-mix drafter: the position exceeds the drafter's range");
            const auto begin = std::chrono::steady_clock::now();
            if (!self.started || self.shadow.restarted()) self.start(anchor, at);
            self.drafter.draft(self.none, depth, out);
            stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        },
        [&](std::span<const std::uint32_t> emitted) { self.drafter.accept(emitted); });
}

const PostMixShadowStats& PostMixDrafter::stats() const noexcept { return impl_->shadow.stats(); }

std::shared_ptr<spec::BlockProposer> PostMixDrafter::block_proposer() {
    auto& self = *impl_;
    if (!self.speculation) {
        if (self.started || self.shadow.stats().rounds != 0U)
            throw std::logic_error("post-mix drafter: the acceptance arm owns this drafter");
        if (self.config.block < 2U) throw std::invalid_argument("post-mix drafter: a block of one row proposes nothing");
        self.speculation = std::make_shared<BlockProposalController<SpeculationOps>>(SpeculationOps{&self},
                                                                                       self.adaptation);
    }
    return self.speculation;
}

BlockProposalStats PostMixDrafter::block_stats() const {
    return impl_->speculation ? impl_->speculation->stats() : BlockProposalStats{};
}

std::string PostMixDrafter::head_json() const {
    const auto& self = *impl_;
    const auto n = [](std::uint64_t value) { return std::to_string(value); };
    const auto shortlist = self.drafter.shortlist_stats();
    char rate[32];
    std::snprintf(rate, sizeof rate, "%.4f", shortlist.shortlist_hit_rate());
    const auto& facts = self.state->facts();
    const auto* feedback = self.speculation ? self.speculation->feedback() : nullptr;
    const auto stats = feedback ? feedback->stats() : DraftSurvivalCalibration::Stats{};
    const auto& schedule = self.schedule;
    const auto reason = [&](bool requested, bool enabled, const char* decline) {
        return !requested ? "off" : schedule.baseline ? "baseline" : enabled ? "enabled" : decline;
    };
    std::string out = "{\"head\":\"" + self.head_name + "\",\"taps\":{\"ring_requested\":" +
        (schedule.ring_requested ? "true" : "false") + ",\"ring\":" + n(facts.tap_ring) +
        ",\"ring_reason\":\"" + reason(schedule.ring_requested, facts.tap_ring != 0U,
                                      facts.window ? "no-capacity-saving" : "full-context") + "\"" +
        ",\"positions\":" + n(facts.max_positions) + ",\"bytes\":" +
        n(self.state->contract().bytes_per_token() * facts.tap_slots()) +
        ",\"tail_requested\":" + (schedule.tail_requested ? "true" : "false") +
        ",\"tail\":" + (tap_tail() ? "true" : "false") +
        ",\"tail_reason\":\"" + reason(schedule.tail_requested, tap_tail(), "full-context") + "\"" +
        ",\"batch_requested\":" + (schedule.batch_requested ? "true" : "false") +
        ",\"batch_reason\":\"" + reason(schedule.batch_requested, facts.tap_batch, "unavailable") + "\"" +
        ",\"batch\":" + (facts.tap_batch ? "true" : "false") + ",\"launches\":" +
        n(self.state->tap_launches()) + ",\"pitched\":" + n(self.state->pitched_launches()) +
        ",\"rows\":" + n(self.state->tap_rows()) + "},\"shortlist\":{\"bound\":" +
        (self.drafter.shortlist_head_bound() ? "true" : "false") + ",\"shortlist_passes\":" +
        n(shortlist.shortlist_steps) + ",\"full_passes\":" + n(shortlist.full_steps) + ",\"fallback_anchor\":" +
        n(shortlist.fallback_anchor) + ",\"fallback_window\":" + n(shortlist.fallback_window) +
        ",\"fallback_unsynced\":" + n(shortlist.fallback_unsynced) + ",\"fallback_unfed\":" +
        n(shortlist.fallback_unfed) + ",\"committed\":" + n(shortlist.committed) + ",\"rare_misses\":" +
        n(shortlist.rare_miss_pressure) + ",\"hit_rate\":" + rate + "},\"width_planner\":{\"bound\":" +
        (self.drafter.width_planner_bound() ? "true" : "false") + ",\"cut\":" + (self.width_cut ? "true" : "false") +
        ",\"planned\":" + n(self.width.planned) + ",\"uncalibrated\":" + n(self.width.uncalibrated) +
        ",\"would_cut\":" + n(self.width.would_cut) + ",\"rows_cut\":" + n(self.width.rows_cut) + ",\"applied\":" +
        n(self.width.applied) + "},\"survival_feedback\":{\"enabled\":" + (feedback ? "true" : "false") +
        ",\"requested\":" + (schedule.feedback_requested ? "true" : "false") +
        ",\"reason\":\"" + reason(schedule.feedback_requested, feedback != nullptr,
                                  "requires-adaptive-speculation-and-width-cut") + "\"" +
        "," + survival_evidence_fields(stats) + "}}";
    return out;
}

}  // namespace strix::spec::dflash
