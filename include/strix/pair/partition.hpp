#pragma once
// Partition of one model over 2 .. N ranks as DATA, chosen separately for the prefill and for the decode (host only,
// model- and vendor-agnostic). A model declares one Spec (its layer count, what a layer reads, how a layer divides and
// what crosses a cut or a join); the cluster declares its ranks, memory and link graph. resolve() prices every form the
// shared evaluators know (strix/pair/split_plan.hpp, called, not copied) for the request's regime and returns the
// partition to execute: which ranks hold which layers, which of them divide a layer between them, what is exchanged at
// each join, where the head and the drafter run and who owns the sequence state.
//
// Forms (a Partition is a line of groups; a group is the ranks that divide the same layers):
//   single   one rank runs the pass (after a prefill on several ranks: the decoder that received the state);
//   replica  every rank holds the whole model and serves its own requests; nothing crosses the link;
//   layers   one rank per group: only the residual row crosses a cut. Prefill windows overlap as a flow shop;
//   rotated  layers serving several ready requests: as many cohorts as stages rotate through the stages, so no stage
//            idles and a cohort's hop hides behind the other cohorts' stage time (decode only);
//   tensor   one group of all ranks: every rank runs every layer on its share, a join after each divided stage;
//   grouped  a line of groups of two ranks: joins stay inside a pair (one exchange each), cuts between the pairs.
//            The form for a ring or line of four or more nodes, where a join over all ranks relays through neighbours;
//   rows     the rows of ONE verify window divided by position over ranks that each hold the whole model: the rank of
//            the earlier rows streams its new K/V one way to the later ranks, which run one layer visit behind
//            (decode with speculation only; the two-rank wire is strix/pair/row_split.hpp).
// The resident pair forms of a deployment are these forms on two ranks, not further ones: a persistent tensor pair is
// `tensor` (state by head share), a layer pair that keeps serving is `layers` with Query::decode_keeps_layers (state by
// layer owner), and the automatic choice between one node and whole-model nodes is `single` / `replica`. A causal row
// split of a verify window is `rows`. More ranks extend the same forms; no form exists per rank count.
// Why the choice is per model and per regime, not one scheme:
//   - a join costs latency + bytes / rate. One decode row is latency bound: every join is one link latency whatever it
//     carries, so a form with 2 joins x layers pays 2 x layers latencies per token and loses to one rank unless the
//     rank's own read time per layer is larger than that. A prefill window is byte bound: the same joins amortise their
//     latency over the window's rows and cost rows x width bytes each, which the next window's compute can overlap.
//   - a routed-expert model reads top_k of its experts per row, so one decode row reads little and gains nothing from a
//     split, while a verify window or a cohort touches many experts and divides well by expert residency;
//   - a model that fits one rank can use replica and rows; one that does not must split its weights (tensor, grouped,
//     layers with layer-owned state) and has no single form.
// Exactness: gather / slots / pick joins keep the one-rank bits. A reduce join (partial sums over a split K) is the
// reference of the engines whose pair is their reference at Spec::reduce_reference_world ranks; at any other world size
// its fold order is a different numeric identity, admitted only when the request allows bit-changing forms.
// Costs are the Spec's declared bytes and the cluster's declared or measured rates: a prediction to compare with a
// receipt (line()), never a speed claim. Callers that hold a measured one-rank pass calibrate the stages first
// (split::with_measured_single); the measured gate stays in strix/pair/planner.hpp.
// Host test: tests/pair_partition_tests.cpp.
// Home: shared (host shared, pair facility). Bound by: no engine yet (prints only).
#include "strix/pair/device_gain.hpp"
#include "strix/pair/split_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::pair::partition {

enum class Phase : std::uint8_t { prefill, decode };
enum class Form : std::uint8_t { single, replica, layers, rotated, tensor, grouped, rows };
inline constexpr std::size_t kForms = 7U;
[[nodiscard]] constexpr const char* form_name(Form f) noexcept {
    constexpr const char* n[] = {"single", "replica", "layers", "rotated", "tensor", "grouped", "rows"};
    return n[static_cast<std::size_t>(f)];
}
enum class StateOwner : std::uint8_t { decoder, layer_owner, head_share, every_rank };
[[nodiscard]] constexpr const char* state_owner_name(StateOwner s) noexcept {
    constexpr const char* n[] = {"decoder", "layer-owner", "head-share", "every-rank"};
    return n[static_cast<std::size_t>(s)];
}

// One model, as its specification declares it. Bytes are what ONE rank alone reads or moves.
struct Spec {
    std::string_view name;
    std::string tensor_prefix;                // checkpoint namespace of the priced trunk
    std::string head_prefix;                  // optional checkpoint name prefix relative to tensor_prefix
    bool native_visits = false;              // price repeated reads and cut the native logical schedule
    std::uint32_t prefill_chunk_rows = 0;    // optional upper width for priced pipeline windows
    std::uint32_t layers = 0;
    std::uint32_t width = 0;                  // residual width (elements)
    double resident_bytes = 0.0;              // weights one rank holds to run the whole model
    // Per layer, per pass: the mixer (attention or recurrence) and the feed-forward part.
    double mixer_bytes = 0.0;                 // mixer weights
    std::uint32_t mixer_units = 1;            // heads / head groups the mixer divides into (1: not divisible)
    double state_bytes_per_context_row = 0.0; // sequence state one row reads per context row, per layer (K/V)
    double state_fixed_bytes = 0.0;           // per layer: fixed-size state (recurrent matrices, convolution history)
    double dense_bytes = 0.0;                 // dense feed-forward weights (0: none)
    std::uint32_t dense_units = 1;            // column blocks
    std::uint32_t experts = 0, top_k = 0;     // routed experts per layer (0: none)
    double expert_bytes = 0.0, shared_expert_bytes = 0.0;
    split::Join expert_join = split::Join::slots; // slots: slot rows travel unreduced (exact); reduce: one partial row per rank
    bool resident_experts = false;           // price expert-ID residency even when a whole model fits
    double head_bytes = 0.0;                  // final norm + output head
    std::uint32_t vocab_units = 1;
    // What crosses the link.
    double join_bytes_per_row = 0.0;          // one joined row of a divided stage (width x element bytes)
    split::Join join = split::Join::gather;   // join of the divided mixer / dense stages
    std::uint32_t reduce_reference_world = 0; // reduce joins are this model's reference at this world size (0: never)
    double seam_bytes_per_row = 0.0;          // residual row(s) crossing a layer cut
    double seam_fixed_bytes = 0.0;            // per pass and cut (message framing)
    std::vector<split::SeamState> seam_state{}; // live-in state the cuts between a producer and its last reader also carry
    double state_bytes_per_row = 0.0;         // sequence state one prompt row leaves, all layers (hand-off, row stream)
    // Compute bound work (prefill windows): per row and layer on the reference rank, divided with the axis.
    double mixer_ms_per_row = 0.0, ffn_ms_per_row = 0.0;
    double fixed_ms_per_layer = 0.0;          // launch-bound work per layer and pass, on every rank
    // Drafter (speculation head) and binder traits.
    bool drafter = false;
    double draft_ms = 0.0;                    // per verify window, one rank
    bool rows_invariant = false;              // a row's result does not depend on the other rows of its pass (rotated, rows)
    bool keys_state_invariant = false;        // imported K/V and recurrent state give the bits of local ones (rows)
};

enum class Graph : std::uint8_t { mesh, ring, line };
struct Cluster {
    std::vector<double> rates;                // read rate per rank, bytes/ms, line order
    std::vector<double> memory_bytes{};       // per rank usable memory (empty: unchecked)
    tp::TripCost link;                        // one exchange on the slowest link of the graph
    Graph graph = Graph::mesh;                // two ranks: irrelevant
    bool concurrent = true;                   // a rank drives all its links at the same time
    double link_rate_uncertainty = 0.0;       // relative half-width of the useful link rate
};
struct Query {
    Phase phase = Phase::decode;
    std::uint32_t rows = 1;                   // prefill: rows per window; decode: rows per request and step (verify window)
    std::uint32_t windows = 1;                // prefill windows
    std::uint32_t ready_requests = 1;         // decode: requests with a step ready
    std::uint64_t context_rows = 0;           // rows already in the sequence state (decode K/V reads)
    bool allow_fast = false;                  // FAST / TURBO profile: bit-changing forms are admissible
    bool decode_keeps_layers = false;         // prefill: the decode keeps the layer split (no hand-off of the state)
    std::span<const std::uint32_t> layer_cuts{}; // declared stage boundaries, empty: optimize the cuts
    bool require_gain = true;                 // explicit placements can use their own measured admission budget
    std::uint32_t layer_stages = 0;            // 0: search stage counts; otherwise pin the number of layer stages
    std::uint32_t pair_cut = 0;                // 0: search the cut of a two-stage line; otherwise pin it
};

struct Group {
    std::uint32_t layer_begin = 0, layer_end = 0;
    std::vector<std::uint32_t> ranks;         // more than one: the ranks divide every layer of the group
};
struct Partition {
    Phase phase = Phase::decode;
    Form form = Form::single;
    bool admissible = false, exact = true;
    std::vector<Group> groups;                // line order; replica / rows: one group per rank over all layers
    std::uint32_t head_rank = 0;              // rank that runs the final norm + head (tensor: every rank's vocab share, pick on 0)
    std::uint32_t drafter_rank = 0;           // rank that drafts (the one that is free when the next window starts)
    StateOwner state = StateOwner::decoder;
    double ms = std::numeric_limits<double>::infinity();  // prefill: whole request; decode: one round of all ready requests
    double compute_ms = 0.0, link_ms = 0.0;
    std::uint32_t trips = 0;                  // exchanges per pass
    double link_bytes = 0.0;                  // bytes on the slowest link per pass (largest sender per exchange)
    double rows_per_s = 0.0;                  // prefill: prompt rows / s; decode: tokens (rows 1) or verify rows / s
    std::string reason;
};
struct Decision {
    Partition chosen;
    std::vector<Partition> all;               // Form order
};

namespace detail {
[[nodiscard]] inline std::uint32_t join_rounds(std::size_t n, const Cluster& c) {
    if (n <= 2U) return 1U;
    const auto m = static_cast<std::uint32_t>(n);
    const std::uint32_t serial = c.concurrent ? 1U : 2U;
    switch (c.graph) {
    case Graph::mesh: return c.concurrent ? 1U : (m % 2U == 0U ? m - 1U : m);
    case Graph::ring: return m / 2U * serial;
    case Graph::line: return (m - 1U) * serial;
    }
    return m;
}
// `price_reduce`: evaluate bit-changing joins too (the caller decides the tier of the result).
[[nodiscard]] inline split::Costs costs(const Cluster& c, const Spec& spec, const Query& q, std::size_t n, bool price_reduce) {
    split::Costs out{{c.rates.begin(), c.rates.begin() + static_cast<std::ptrdiff_t>(n)}, c.link, spec.seam_bytes_per_row,
                     q.allow_fast || price_reduce};
    out.join_rounds = join_rounds(n, c);
    out.join_relay = n > 2U && c.graph != Graph::mesh;
    out.hop_fixed_bytes = spec.seam_fixed_bytes;
    out.context_rows = static_cast<double>(q.context_rows);
    out.seam_state = spec.seam_state;
    return out;
}
// Bytes of one pass on the link (the estimate's link time covers `windows` passes, its trips one).
[[nodiscard]] inline double bytes_of(const split::Estimate& e, const tp::TripCost& link, double windows) {
    return link.bytes_per_ms > 0.0 ? std::max(0.0, e.link_ms / windows - link.latency_ms * double(e.trips)) * link.bytes_per_ms : 0.0;
}
}  // namespace detail

// The model's pass as split stages: per layer a mixer stage (heads), then the feed-forward stage (routed slots or
// dense columns), then the head (vocab, argmax pick). `resident` routes every slot to the rank keeping its expert.
[[nodiscard]] inline std::vector<split::Stage> stages(const Spec& m, const Query& q, bool expert_resident) {
    if (m.layers == 0U) throw std::invalid_argument("partition: a model needs layers");
    std::vector<split::Stage> s;
    s.reserve(2U * m.layers + 1U);
    const bool prefill = q.phase == Phase::prefill;
    for (std::uint32_t l = 0; l < m.layers; ++l) {
        split::Stage mix;
        mix.name = "mixer";
        mix.layer = l;
        mix.axis = m.mixer_units > 1U ? split::Axis::heads : split::Axis::replicated;
        mix.units = std::max(m.mixer_units, 1U);
        mix.bytes = m.mixer_bytes + m.state_fixed_bytes;
        mix.bytes_per_row = m.state_bytes_per_context_row * static_cast<double>(q.context_rows);
        mix.ms_per_row = prefill ? m.mixer_ms_per_row : 0.0;
        mix.fixed_ms = m.fixed_ms_per_layer;
        if (m.mixer_units > 1U) { mix.join = m.join; mix.join_bytes_per_row = m.join_bytes_per_row; }
        s.push_back(mix);
        split::Stage ffn;
        ffn.layer = l;
        ffn.ms_per_row = prefill ? m.ffn_ms_per_row : 0.0;
        if (m.experts != 0U) {
            ffn.name = "experts";
            ffn.axis = split::Axis::slots;
            ffn.units = m.top_k;
            ffn.pool = m.experts;
            ffn.bytes = m.expert_bytes;
            ffn.extra_slot_bytes = m.shared_expert_bytes;
            ffn.resident = expert_resident && (m.expert_join == split::Join::slots || m.expert_join == split::Join::reduce);
            ffn.join = m.expert_join;
            ffn.join_bytes_per_row = m.join_bytes_per_row;
            if (m.expert_join == split::Join::slots)
                ffn.extra_join_bytes = m.shared_expert_bytes > 0.0 ? m.join_bytes_per_row : 0.0;
        } else {
            ffn.name = "dense";
            ffn.axis = m.dense_units > 1U ? split::Axis::columns : split::Axis::replicated;
            ffn.units = std::max(m.dense_units, 1U);
            ffn.bytes = m.dense_bytes;
            if (m.dense_units > 1U) { ffn.join = m.join; ffn.join_bytes_per_row = m.join_bytes_per_row; }
        }
        s.push_back(ffn);
    }
    split::Stage head;
    head.name = "head";
    head.layer = m.layers - 1U;
    head.axis = m.vocab_units > 1U ? split::Axis::vocab : split::Axis::replicated;
    head.units = std::max(m.vocab_units, 1U);
    head.bytes = m.head_bytes;
    if (m.vocab_units > 1U) head.join = split::Join::pick;
    s.push_back(head);
    return s;
}

// Layer cuts of the uncosted baseline for `ranks` equal stages: layers / ranks each, the remainder one layer each to
// the stages before the last, from the back (the last stage also runs the head). Used when no rate is declared.
[[nodiscard]] inline std::vector<std::uint32_t> even_cuts(std::uint32_t layers, std::uint32_t ranks) {
    if (ranks == 0U || layers < ranks) throw std::invalid_argument("partition: fewer layers than stages");
    std::vector<std::uint32_t> count(ranks, layers / ranks);
    for (std::uint32_t i = 0; i < layers % ranks; ++i) count[ranks - 2U - i] += 1U;
    std::vector<std::uint32_t> cuts;
    std::uint32_t at = 0;
    for (std::uint32_t r = 0; r + 1U < ranks; ++r) cuts.push_back(at += count[r]);
    return cuts;
}

// Every form for this request over the first `ranks` ranks of the cluster; the fastest admissible wins, a tie keeps the
// earlier form (the simpler one).
[[nodiscard]] inline Decision resolve(const Spec& m, const Cluster& c, const Query& q, std::uint32_t ranks) {
    if (ranks == 0U || c.rates.size() < ranks) throw std::invalid_argument("partition: the cluster declares fewer ranks");
    if (q.rows == 0U || q.ready_requests == 0U) throw std::invalid_argument("partition: rows and ready requests must be > 0");
    if (!std::isfinite(c.link_rate_uncertainty) || c.link_rate_uncertainty < 0.0 || c.link_rate_uncertainty >= 1.0)
        throw std::invalid_argument("partition: link rate uncertainty must be in [0, 1)");
    std::vector<split::Group> fixed_layers;
    if (!q.layer_cuts.empty()) {
        if (q.layer_cuts.size() >= ranks) throw std::invalid_argument("partition: more layer stages than ranks");
        std::uint32_t previous = 0;
        for (const auto cut : q.layer_cuts) {
            if (cut <= previous || cut >= m.layers) throw std::invalid_argument("partition: invalid layer cut");
            fixed_layers.push_back({cut, {static_cast<std::uint32_t>(fixed_layers.size())}});
            previous = cut;
        }
        fixed_layers.push_back({m.layers, {static_cast<std::uint32_t>(fixed_layers.size())}});
    }
    const bool prefill = q.phase == Phase::prefill;
    const std::size_t n = ranks;
    const auto fits = [&](std::size_t r, double bytes) { return c.memory_bytes.size() <= r || c.memory_bytes[r] <= 0.0 || bytes <= c.memory_bytes[r]; };
    bool whole_everywhere = true, whole_somewhere = false;
    for (std::size_t r = 0; r < n; ++r) { const bool f = fits(r, m.resident_bytes); whole_everywhere = whole_everywhere && f; whole_somewhere = whole_somewhere || f; }
    // A model whose reference folds partial sums over `ref_world` ranks keeps its bits only where every layer runs on
    // exactly that many ranks; a model without such a reference keeps them wherever its joins are exact.
    const bool folds = m.join == split::Join::reduce || (m.experts != 0U && m.expert_join == split::Join::reduce);
    const std::uint32_t ref_world = folds ? m.reduce_reference_world : 0U;
    const auto world_exact = [&](std::uint32_t layer_world, bool joins_exact) { return ref_world == 0U ? joins_exact : layer_world == ref_world; };
    const auto tier = [&](Partition& p, bool exact) {
        p.exact = exact;
        if (!exact && !q.allow_fast) { p.admissible = false; p.reason = "not the model's reference arithmetic: needs a FAST or TURBO profile"; }
    };
    const auto groups_fit = [&](const Partition& p) {
        for (const auto& g : p.groups)
            for (const auto r : g.ranks)
                if (!fits(r, m.resident_bytes * double(g.layer_end - g.layer_begin) / double(m.layers) / double(g.ranks.size()))) return false;
        return true;
    };
    const std::uint32_t pass_rows = prefill ? q.rows : q.rows * q.ready_requests;
    const split::Pass pass{prefill ? split::Regime::prefill : q.rows > 1U ? split::Regime::verify : split::Regime::decode, pass_rows,
                           prefill ? std::max(q.windows, 1U) : 1U};
    const auto model = stages(m, q, m.resident_experts || !whole_everywhere);
    const double out_rows = prefill ? double(q.rows) * double(pass.windows) : double(pass_rows);
    const double draft = !prefill && m.drafter && q.rows > 1U ? m.draft_ms : 0.0;
    const double handoff = prefill && !q.decode_keeps_layers ? c.link.ms(m.state_bytes_per_row * out_rows) : 0.0;

    Decision d;
    d.all.resize(kForms);
    for (std::size_t f = 0; f < kForms; ++f) { d.all[f].form = static_cast<Form>(f); d.all[f].phase = q.phase; }
    const auto finish = [&](Partition& p, const split::Estimate& e, double extra_ms, std::uint32_t layer_world) {
        p.admissible = true;
        tier(p, world_exact(layer_world, e.exact));
        if (p.admissible && !groups_fit(p)) { p.admissible = false; p.reason = "a rank's share of the weights does not fit"; }
        p.compute_ms = e.compute_ms + draft;
        p.link_ms = e.link_ms + extra_ms;
        p.ms = p.compute_ms + p.link_ms;
        p.trips = e.trips;
        p.link_bytes = detail::bytes_of(e, c.link, double(pass.windows));
        p.rows_per_s = p.ms > 0.0 ? 1000.0 * out_rows / p.ms : 0.0;
    };
    const auto line_groups = [&](Partition& p, std::span<const std::uint32_t> cuts) {
        std::uint32_t at = 0;
        for (std::uint32_t g = 0; g <= cuts.size(); ++g) {
            const std::uint32_t end = g < cuts.size() ? cuts[g] : m.layers;
            p.groups.push_back({at, end, {g}});
            at = end;
        }
        p.head_rank = static_cast<std::uint32_t>(cuts.size());
    };

    // single: the fastest rank that holds the whole model
    {
        Partition& p = d.all[static_cast<std::size_t>(Form::single)];
        for (std::size_t r = 0; r < n; ++r) {
            if (!fits(r, m.resident_bytes)) continue;
            const double ms = split::single_pass_ms(model, pass, c.rates[r]) * double(pass.windows) + draft;
            if (ms < p.ms) { p.ms = p.compute_ms = ms; p.groups = {{0U, m.layers, {static_cast<std::uint32_t>(r)}}}; p.head_rank = p.drafter_rank = static_cast<std::uint32_t>(r); }
        }
        p.admissible = std::isfinite(p.ms);
        p.rows_per_s = p.admissible ? 1000.0 * out_rows / p.ms : 0.0;
        if (!p.admissible) p.reason = "does not fit one rank";
        else tier(p, world_exact(1U, true));
    }
    // replica: every rank its own requests (decode with at least two ready requests)
    {
        Partition& p = d.all[static_cast<std::size_t>(Form::replica)];
        if (prefill) p.reason = "one prompt is one request";
        else if (n < 2U || q.ready_requests < 2U) p.reason = "needs two ranks and two ready requests";
        else if (!whole_everywhere) p.reason = "the whole model does not fit every rank";
        else {
            const std::uint32_t share = (q.ready_requests + ranks - 1U) / ranks;
            split::Pass sub = pass;
            sub.rows = q.rows * share;
            double ms = 0.0;
            for (std::size_t r = 0; r < n; ++r) ms = std::max(ms, split::single_pass_ms(model, sub, c.rates[r]));
            p.admissible = true;
            p.state = StateOwner::every_rank;
            p.ms = p.compute_ms = ms + draft;
            p.rows_per_s = 1000.0 * out_rows / p.ms;
            for (std::uint32_t r = 0; r < ranks; ++r) p.groups.push_back({0U, m.layers, {r}});
            tier(p, world_exact(1U, true));
        }
    }
    if (n >= 2U) {
        // layers: the best line of 2 .. n stages (+ the state hand-off to the decoder unless the decode keeps the split)
        Partition& lay = d.all[static_cast<std::size_t>(Form::layers)];
        split::Estimate best;
        best.admissible = false;
        const auto first_stage_count = q.layer_stages ? std::max(q.layer_stages, 2U) : 2U;
        const auto last_stage_count = q.layer_stages ? std::min(q.layer_stages, ranks) : ranks;
        for (std::uint32_t k = first_stage_count; k <= last_stage_count; ++k) {
            if (!fixed_layers.empty() && k != fixed_layers.size()) continue;
            const auto cst = detail::costs(c, m, q, k, true);
            auto e = !fixed_layers.empty() ? split::grouped(model, pass, cst, fixed_layers) :
                k == 2U ? split::layers(model, pass, cst, q.pair_cut) : split::layers_chain(model, pass, cst, k);
            if (k == 2U && e.admissible && e.cuts.empty()) e.cuts = {e.cut};
            if (e.admissible && (!best.admissible || e.ms < best.ms)) best = e;
        }
        if (!best.admissible) lay.reason = "fewer layers than stages";
        else {
            const bool keeps = !prefill || q.decode_keeps_layers || !whole_somewhere;   // no rank can take the whole state
            line_groups(lay, best.cuts);
            lay.state = keeps ? StateOwner::layer_owner : StateOwner::decoder;
            lay.drafter_rank = 0U;
            finish(lay, best, keeps ? 0.0 : handoff, 1U);
        }
        // rotated: as many cohorts as stages rotate through a layer line (several ready requests)
        Partition& rot = d.all[static_cast<std::size_t>(Form::rotated)];
        if (prefill) rot.reason = "decode only";
        else if (!best.admissible) rot.reason = "fewer layers than stages";
        else if (!m.rows_invariant && !q.allow_fast) rot.reason = "needs a row-invariant batched pass (binder trait)";
        else {
            const auto k = static_cast<std::uint32_t>(best.cuts.size() + 1U);
            if (q.ready_requests < k) rot.reason = "needs one ready request per stage";
            else {
                split::Pass cohort = pass;
                cohort.rows = q.rows * ((q.ready_requests + k - 1U) / k);
                cohort.windows = 1U;
                const auto cst = detail::costs(c, m, q, k, true);
                const auto cohort_cost = [&] {
                    return fixed_layers.empty() ? split::layers_chain(model, cohort, cst, k)
                                                : split::grouped(model, cohort, cst, fixed_layers);
                };
                const auto one = cohort_cost();
                cohort.windows = 2U;
                const auto two = cohort_cost();
                const double slowest = two.compute_ms - one.compute_ms;   // the flow shop's bottleneck stage
                // A cohort returns to stage 0 after every stage and k hops (the ids travel back); the round is the
                // longer of that cycle and k visits of the slowest stage.
                // the widest of the round's cuts (a cut that carries live-in state; else the residual rows)
                double hop_bytes = m.seam_bytes_per_row * double(cohort.rows);
                if (cst.cut_aware())
                    for (const auto cut : one.cuts) hop_bytes = std::max(hop_bytes, cst.hop_bytes(cut, cohort.rows));
                const double hop = c.link.ms(hop_bytes);
                const double cycle = one.compute_ms + double(k) * hop;
                line_groups(rot, one.cuts);
                rot.state = StateOwner::layer_owner;
                rot.admissible = true;
                tier(rot, m.rows_invariant && world_exact(1U, true));
                if (rot.admissible && !groups_fit(rot)) { rot.admissible = false; rot.reason = "a stage's layers do not fit its rank"; }
                rot.ms = std::max(double(k) * slowest, cycle) + draft;
                rot.link_ms = std::min(double(k) * hop, rot.ms - draft);
                rot.compute_ms = rot.ms - rot.link_ms;
                rot.trips = k * k;
                rot.link_bytes = hop_bytes;
                rot.rows_per_s = 1000.0 * out_rows / rot.ms;
            }
        }
        // tensor: one group of all ranks
        Partition& ten = d.all[static_cast<std::size_t>(Form::tensor)];
        {
            const auto e = split::tensor(model, pass, detail::costs(c, m, q, n, true));
            Group g{0U, m.layers, {}};
            for (std::uint32_t r = 0; r < ranks; ++r) g.ranks.push_back(r);
            ten.groups = {g};
            ten.state = StateOwner::head_share;
            finish(ten, e, 0.0, ranks);
        }
        // grouped: a line of pairs (four or more ranks; three: a pair and one rank)
        Partition& grp = d.all[static_cast<std::size_t>(Form::grouped)];
        if (n < 3U) grp.reason = "needs three or more ranks";
        else if (m.layers < (ranks + 1U) / 2U) grp.reason = "fewer layers than groups";
        else {
            std::vector<split::Group> groups;
            double total = 0.0, acc = 0.0;
            for (std::size_t r = 0; r < n; ++r) total += c.rates[r];
            for (std::uint32_t r = 0; r < ranks; r += 2U) {
                split::Group g;
                g.ranks.push_back(r);
                acc += c.rates[r];
                if (r + 1U < ranks) { g.ranks.push_back(r + 1U); acc += c.rates[r + 1U]; }
                // Every group keeps at least one layer and leaves one for each group after it.
                const auto end = static_cast<std::uint32_t>(std::lround(double(m.layers) * acc / total));
                const std::uint32_t after = (ranks + 1U) / 2U - static_cast<std::uint32_t>(groups.size()) - 1U;
                const std::uint32_t prev = groups.empty() ? 0U : groups.back().end;
                g.end = after == 0U ? m.layers : std::clamp(end, prev + 1U, m.layers - after);
                groups.push_back(std::move(g));
            }
            const auto e = split::grouped(model, pass, detail::costs(c, m, q, n, true), groups);
            std::uint32_t at = 0;
            for (const auto& g : groups) { grp.groups.push_back({at, g.end, g.ranks}); at = g.end; }
            grp.head_rank = groups.back().ranks.front();
            grp.state = StateOwner::layer_owner;
            // Every layer runs on a pair when the rank count is even (each pair folds as a reference pair); an odd count
            // leaves one group on a single rank.
            finish(grp, e, 0.0, ranks % 2U == 0U ? 2U : 0U);
        }
        // rows: one verify window divided by position over whole-model ranks
        Partition& row = d.all[static_cast<std::size_t>(Form::rows)];
        if (prefill || q.rows < 2U * ranks || q.ready_requests != 1U) row.reason = "one request's verify window of at least two rows per rank";
        else if (!whole_everywhere) row.reason = "the whole model does not fit every rank";
        else if (!(m.rows_invariant && m.keys_state_invariant) && !q.allow_fast) row.reason = "needs the row, key and state invariance traits (or a FAST profile)";
        else {
            split::Pass part = pass;
            part.rows = (q.rows + ranks - 1U) / ranks;
            double slowest = 0.0;
            for (std::size_t r = 0; r < n; ++r) slowest = std::max(slowest, split::single_pass_ms(model, part, c.rates[r]));
            // Rank j runs j layer visits behind rank 0; the K/V of the earlier rows streams one way (the last link of a
            // line carries the rows of every earlier rank); then one verdict and one commit along the line.
            const double lag = slowest * double(ranks - 1U) / double(m.layers);
            const double stream = m.state_bytes_per_row * double(part.rows) * double(ranks - 1U);
            row.admissible = true;
            tier(row, m.rows_invariant && m.keys_state_invariant && world_exact(1U, true));
            row.state = StateOwner::every_rank;
            row.compute_ms = slowest + lag + draft;
            row.trips = 2U * (ranks - 1U);
            row.link_bytes = stream;
            row.link_ms = double(row.trips) * c.link.latency_ms + (c.link.bytes_per_ms > 0.0 ? stream / c.link.bytes_per_ms : 0.0);
            row.ms = row.compute_ms + row.link_ms;
            row.rows_per_s = 1000.0 * out_rows / row.ms;
            for (std::uint32_t r = 0; r < ranks; ++r) row.groups.push_back({0U, m.layers, {r}});
        }
    } else {
        for (const Form f : {Form::layers, Form::rotated, Form::tensor, Form::grouped, Form::rows}) d.all[static_cast<std::size_t>(f)].reason = "one rank";
    }
    // The lower bound on useful link rate conservatively bounds the whole modeled exchange time.
    const double link_time_uncertainty = c.link_rate_uncertainty / (1.0 - c.link_rate_uncertainty);
    const Partition& alone = d.all[static_cast<std::size_t>(Form::single)];
    if (q.require_gain && alone.admissible) {
        for (auto& p : d.all) {
            if (!p.admissible || p.form == Form::single || p.form == Form::replica) continue;
            if (!planner::DeviceGain{alone.ms, p.ms, p.link_ms * link_time_uncertainty}.clears()) {
                p.admissible = false;
                p.reason = "does not beat one rank after link cost uncertainty";
            }
        }
    }
    d.chosen = d.all[0];
    for (const auto& p : d.all)
        if (p.admissible && (!d.chosen.admissible || p.ms < d.chosen.ms)) d.chosen = p;
    return d;
}

// One receipt line: the partition and its prediction (compare with the measured pass; never a speed claim).
[[nodiscard]] inline std::string line(const Spec& m, const Partition& p) {
    std::string groups;
    for (const auto& g : p.groups) {
        groups += (groups.empty() ? "" : "|") + std::to_string(g.layer_begin) + "-" + std::to_string(g.layer_end) + "@";
        for (std::size_t i = 0; i < g.ranks.size(); ++i) groups += (i ? "+" : "") + std::to_string(g.ranks[i]);
    }
    char text[320];
    std::snprintf(text, sizeof text, " head=%u drafter=%u state=%s exact=%s pred_ms=%.3f compute_ms=%.3f link_ms=%.3f trips=%u link_bytes=%.0f rows_per_s=%.1f",
                  p.head_rank, p.drafter_rank, state_owner_name(p.state), p.exact ? "E0" : "FAST", p.ms, p.compute_ms, p.link_ms,
                  p.trips, p.link_bytes, p.rows_per_s);
    return std::string("partition: model=") + std::string(m.name) + " phase=" + (p.phase == Phase::prefill ? "prefill" : "decode") +
           " form=" + form_name(p.form) + " groups=" + groups + text + " evidence=prediction" +
           (p.reason.empty() ? "" : " note=\"" + p.reason + "\"");
}

}  // namespace strix::pair::partition
