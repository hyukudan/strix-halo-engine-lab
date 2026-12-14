#pragma once

// How a model divides over ranks, ONE description for every regime (host only, model- and vendor-agnostic).
// A binding lists its pass as Stages in execution order: what each stage reads, on which axis it can be divided, and
// what must be exchanged after it so that every rank holds the rows the next stage needs. The planner turns that list
// into the per-regime cost of each candidate form and keeps the fastest admissible one:
//   single  - one rank runs the pass;
//   layers  - contiguous layer stages on a line of ranks (strix/pair/layer_pipeline.hpp): one row of one stream visits the
//             stages one after the other, prompt windows overlap as a flow shop (strix/pair/chain.hpp is the N-device form);
//   tensor  - every rank runs every stage on its share of the axis (strix/pair/column_split.hpp shares, strix/pair/
//             tp_layout.hpp joins), all ranks read their weights AT THE SAME TIME; joins are on every rank's critical path.
// Exactness is a property of the join, so the plan says per stage whether the split keeps the one-rank bits:
//   gather - all-gather of output shares, every element computed by one rank in the one-rank arithmetic: exact;
//   slots  - routed slots (experts selected per row) computed whole by one rank each, the slot rows exchanged unreduced
//            and combined by every rank over all slots in slot order (the one-rank combine): exact. Whole-model ranks
//            take any slot (counts by assign_slots); a `resident` stage (split weights: rank r keeps a range of expert
//            ids, strix/pair/expert_residency.hpp) runs each slot on the rank keeping its expert, so the counts follow
//            the route and the barrier is priced as an expectation over them (two ranks: exact; more: an upper bound);
//   pick   - argmax candidates (value, index) folded in rank order, ties to the lowest index (tp_layout.hpp ArgPick): exact;
//   reduce - partial sums over a split K added in rank order: FAST (bits change unless the one-rank engine adds the same
//            partials); refused unless the caller allows bit-changing forms.
// Costs are measured, never assumed: per-rank read rate (bytes/ms), a per-stage efficiency (the fraction of that rate the
// stage's kernels reach), launch-bound fixed ms, and the exchange cost latency + bytes / rate (tp::TripCost). A segment
// between two joins ends with a barrier: its time is the slowest rank's, then the exchange.
// Home: shared (host shared). Bound by: qwen35 dense HIP exact TP decode (apps/hip_qwen35_decode_main.hip; rates from the
// topology declaration, trip cost measured at start-up: strix/pair/tp_inputs.hpp). Prefill windows and verify rows
// (speculation) use the same stages.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "strix/pair/column_split.hpp"
#include "strix/pair/expert_residency.hpp"

namespace strix::pair::split {

enum class Axis : std::uint8_t { replicated, heads, columns, slots, vocab };
enum class Join : std::uint8_t { none, gather, slots, pick, reduce };
[[nodiscard]] constexpr bool exact(Join j) noexcept { return j != Join::reduce; }

struct Stage {
    std::string_view name;
    std::uint32_t layer = 0;           // trunk layer the stage belongs to (layer cuts fall between layers)
    Axis axis = Axis::replicated;
    std::uint32_t units = 1;           // indivisible units on the axis: heads, 64-column blocks, vocab blocks; slots: per row
    double bytes = 0.0;                // read per pass by one rank alone, independent of rows (weights); slots: ONE slot
    double bytes_per_row = 0.0;        // read per row (KV, state), divided with the axis
    double ms_per_row = 0.0;           // compute per row by one rank alone (prefill windows); divided with the axis
    double extra_slot_bytes = 0.0;     // slots: one always-present unit (e.g. a shared expert), placed whole on rank 0
    std::uint32_t pool = 0;            // slots: bank size; R rows touch pool x (1 - (1 - units/pool)^R) distinct slots
    double efficiency = 1.0;           // fraction of the rank's read rate this stage's kernels reach (measured class)
    double fixed_ms = 0.0;             // launch-bound work per pass, on every rank whatever its share
    Join join = Join::none;            // exchange after the stage
    double join_bytes_per_row = 0.0;   // gather / reduce / pick: bytes of the joined row; slots: bytes of ONE slot row
    double extra_join_bytes = 0.0;     // slots: bytes per row of the always-present unit's output
    bool resident = false;             // slots: each slot runs on the rank keeping its expert (needs pool and slots/reduce join)
};

enum class Regime : std::uint8_t { decode, verify, prefill };
struct Pass {
    Regime regime = Regime::decode;
    std::uint32_t rows = 1;            // rows per pass: 1 (decode), R (verify), window rows (prefill)
    std::uint32_t windows = 1;         // passes in the request (prefill windows); decode / verify: 1
};

enum class Form : std::uint8_t { single, layers, tensor };
[[nodiscard]] inline const char* form_name(Form f) noexcept {
    return f == Form::single ? "single" : f == Form::layers ? "layers" : "tensor";
}

// Distinct slots R rows touch: units for one row; for R rows the expected union over a uniform independent route, an
// UPPER bound (neighbouring rows' routes correlate). Rounded up, at most pool.
[[nodiscard]] inline std::uint32_t touched_slots(const Stage& s, std::uint32_t rows) {
    if (s.units == 0U || rows == 0U) throw std::invalid_argument("split: slot stage needs units > 0 and rows > 0");
    if (rows == 1U || s.pool == 0U) return s.units;
    if (s.units > s.pool) throw std::invalid_argument("split: slots per row exceed the pool");
    const double k = static_cast<double>(s.units), e = static_cast<double>(s.pool);
    const double u = e * (1.0 - std::pow(1.0 - k / e, static_cast<double>(rows)));
    return static_cast<std::uint32_t>(std::min(e, std::ceil(u - 1e-9)));
}

// Slots over ranks: rank 0 takes the always-present unit and s0 slots, ranks 1.. share the rest by rate (split_units);
// s0 minimises the slowest rank (ties: the smaller s0). Slot ORDER does not matter for the bits (the combine runs over all
// slots in slot order on every rank); counts are what the plan needs. Returns slots per rank.
[[nodiscard]] inline std::vector<std::uint32_t> assign_slots(std::uint32_t slots, double slot_bytes, double extra_bytes,
                                                             std::span<const double> rates) {
    if (rates.empty()) throw std::invalid_argument("split: no rank");
    std::vector<std::uint32_t> best(rates.size(), 0U);
    if (rates.size() == 1U) { best[0] = slots; return best; }
    double best_ms = std::numeric_limits<double>::infinity();
    for (std::uint32_t s0 = 0; s0 <= slots; ++s0) {
        const auto rest = tp::split_units(slots - s0, rates.subspan(1));
        double worst = (extra_bytes + static_cast<double>(s0) * slot_bytes) / rates[0];
        for (std::size_t r = 1; r < rates.size(); ++r)
            worst = std::max(worst, static_cast<double>(rest[r - 1U].size()) * slot_bytes / rates[r]);
        if (worst < best_ms) {
            best_ms = worst;
            best[0] = s0;
            for (std::size_t r = 1; r < rates.size(); ++r) best[r] = rest[r - 1U].size();
        }
    }
    return best;
}

// Live-in state a layer cut carries besides the residual rows: the per-row output of layer `producer` that the layers
// up to `last_reader` read (a compressed K/V entry, a selection, a candidate row), so every cut K (first layer of the
// later stage) with producer < K <= last_reader sends it with the rows of the pass.
struct SeamState {
    std::uint32_t producer = 0, last_reader = 0;
    double bytes_per_row = 0.0;          // per row of the pass
    double bytes_per_context_row = 0.0;  // per row of the pass and per row already in the sequence (state that grows)
    double fixed_bytes = 0.0;            // per pass (the section's framing)
    [[nodiscard]] constexpr bool crosses(std::uint32_t cut) const noexcept { return producer < cut && cut <= last_reader; }
};

struct Costs {
    std::vector<double> rates;         // read rate per rank, bytes/ms (measured); rank order = line order
    tp::TripCost link;                 // one exchange: latency + bytes / rate (measured on the pair transport)
    double hop_bytes_per_row = 0.0;    // layers form: residual row crossing a cut
    bool allow_fast = false;           // admit bit-changing joins (reduce)
    bool split_weights = false;        // the whole model does not fit one rank: the single form is not admissible
    // More than two ranks (two ranks never read these: one join is one exchange, one cut has one hop).
    std::vector<tp::TripCost> hops{};  // layers form: the link of line boundary i (rank i -> i + 1); empty: `link` for all
    std::uint32_t join_rounds = 0;     // tensor form: exchanges in series per join; 0: every pair of the mesh in turn
    bool join_relay = false;           // tensor form: shares reach far ranks through neighbours, round k carries k shares
    // Layers forms, a cut that carries more than rows x hop_bytes_per_row (all empty / 0: that product, as before).
    double hop_fixed_bytes = 0.0;      // per pass and cut (message framing)
    double context_rows = 0.0;         // rows already in the sequence (SeamState::bytes_per_context_row)
    std::vector<SeamState> seam_state{};
    [[nodiscard]] bool cut_aware() const noexcept { return hop_fixed_bytes != 0.0 || !seam_state.empty(); }
    // Bytes of one pass of `rows` rows over the cut before layer `cut`.
    [[nodiscard]] double hop_bytes(std::uint32_t cut, std::uint32_t rows) const noexcept {
        const double r = static_cast<double>(rows);
        double bytes = hop_bytes_per_row * r;
        if (!cut_aware()) return bytes;
        bytes += hop_fixed_bytes;
        for (const auto& s : seam_state)
            if (s.crosses(cut)) bytes += (s.bytes_per_row + s.bytes_per_context_row * context_rows) * r + s.fixed_bytes;
        return bytes;
    }
};

struct Estimate {
    Form form = Form::single;
    bool admissible = true;
    bool exact = true;
    std::uint32_t ranks = 1, trips = 0, cut = 0;  // cut: layers form, first layer of the second stage
    double ms = 0.0;                   // whole request: windows x pass (tensor, single) or flow shop (layers)
    double compute_ms = 0.0, link_ms = 0.0;
    std::vector<double> rank_bytes;    // bytes each rank reads per pass (tensor)
    std::vector<std::uint32_t> cuts{}; // layers form: first layer of stage 1, 2, ... (cuts[0] == cut); grouped: of each group
};

namespace detail {
[[nodiscard]] inline double stage_ms(const Stage& s, double bytes, double row_ms, double rate) {
    if (!(s.efficiency > 0.0) || s.efficiency > 1.0) throw std::invalid_argument("split: stage efficiency must be in (0, 1]");
    return std::max(bytes / (rate * s.efficiency), row_ms) + s.fixed_ms;
}
[[nodiscard]] inline double alone_bytes(const Stage& s, std::uint32_t rows) {
    const double rowb = s.bytes_per_row * static_cast<double>(rows);
    return s.axis == Axis::slots ? static_cast<double>(touched_slots(s, rows)) * s.bytes + s.extra_slot_bytes + rowb
                                 : s.bytes + rowb;
}
inline void check(std::span<const Stage> stages, const Costs& c) {
    if (stages.empty()) throw std::invalid_argument("split: no stage");
    if (c.rates.empty()) throw std::invalid_argument("split: no rank");
    for (const double r : c.rates)
        if (!std::isfinite(r) || r <= 0.0) throw std::invalid_argument("split: every rank rate must be finite and > 0");
    if (!(c.hop_fixed_bytes >= 0.0) || !(c.context_rows >= 0.0)) throw std::invalid_argument("split: negative seam cost");
    for (const auto& s : c.seam_state)
        if (s.last_reader < s.producer || !(s.bytes_per_row >= 0.0) || !(s.bytes_per_context_row >= 0.0) || !(s.fixed_bytes >= 0.0))
            throw std::invalid_argument("split: a seam state needs producer <= last_reader and nonnegative bytes");
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const auto& s = stages[i];
        if (s.axis != Axis::replicated && s.units == 0U) throw std::invalid_argument("split: a divided stage needs units");
        if (i && s.layer < stages[i - 1U].layer) throw std::invalid_argument("split: stages must be in layer order");
        if (s.bytes < 0.0 || s.bytes_per_row < 0.0 || s.ms_per_row < 0.0 || s.fixed_ms < 0.0 || s.join_bytes_per_row < 0.0)
            throw std::invalid_argument("split: negative cost");
        if (s.resident && (s.axis != Axis::slots || (s.join != Join::slots && s.join != Join::reduce) || s.pool < s.units || s.pool == 0U))
            throw std::invalid_argument("split: a resident stage needs the slots axis, a slots or reduce join and a pool >= units");
    }
}
// Exchanges in series that one join of `n` ranks costs. Two ranks: one symmetric swap. More: every pair of the mesh in
// turn as a round-robin (n - 1 rounds for an even n, n for an odd one; dist/mesh.hpp is the host form), unless the
// caller states the rounds of its link graph (links that run at the same time, or a relay through neighbours).
[[nodiscard]] inline std::uint32_t join_rounds(std::size_t n, const Costs& c) {
    if (n <= 2U) return 1U;
    if (c.join_rounds != 0U) return c.join_rounds;
    return static_cast<std::uint32_t>(n % 2U == 0U ? n - 1U : n);
}
// Link time of one join whose largest share is `bytes`. Two ranks: exactly one trip (the pair pricing, bit for bit).
// `shares`: the join moves every rank's own share (gather, slots), so a relay round forwards the shares it already holds,
// at most those of the other ranks; a folded row (reduce, pick) keeps its size.
[[nodiscard]] inline double join_ms(std::size_t n, const Costs& c, double bytes, bool shares) {
    double ms = c.link.ms(bytes);
    const std::uint32_t rounds = join_rounds(n, c);
    for (std::uint32_t k = 1; k < rounds; ++k)
        ms += c.link.ms(c.join_relay && shares ? bytes * static_cast<double>(std::min<std::size_t>(k + 1U, n - 1U)) : bytes);
    return ms;
}
}  // namespace detail

// One pass on rank `r` alone (single form), ms.
[[nodiscard]] inline double single_pass_ms(std::span<const Stage> stages, const Pass& p, double rate) {
    double t = 0.0;
    for (const auto& s : stages)
        t += detail::stage_ms(s, detail::alone_bytes(s, p.rows), s.ms_per_row * static_cast<double>(p.rows), rate);
    return t;
}

// A measured one-rank pass prices what the stage model cannot see (launch-bound kernels, host gaps between launches, a
// read rate below the declared one): residual = measured_ms - single_pass_ms(stages, p, rate) is appended as ONE
// replicated stage of fixed ms, paid on every rank whatever its share, so the single and the tensor forms both carry it.
// Attributing the whole residual to fixed work is the conservative side for a multi-rank form (a read-efficiency shortfall
// would shrink with the split). A residual below zero (the model is slower than measured) is not priced. `rate`: the read
// rate (bytes/ms) of the rank whose pass was measured (an agreed max over ranks pairs with the slowest declared rate).
struct Calibration {
    double model_ms = 0.0;     // single_pass_ms of the stages before the residual stage
    double measured_ms = 0.0;  // the measured one-rank pass
    double fixed_ms = 0.0;     // the residual appended (>= 0)
};
[[nodiscard]] inline Calibration with_measured_single(std::vector<Stage>& stages, const Pass& p, double rate, double measured_ms) {
    if (!std::isfinite(measured_ms) || !(measured_ms > 0.0)) throw std::invalid_argument("split plan: measured pass must be > 0 ms");
    if (!std::isfinite(rate) || !(rate > 0.0)) throw std::invalid_argument("split plan: calibration rate must be > 0");
    Calibration c;
    c.model_ms = single_pass_ms(stages, p, rate);
    c.measured_ms = measured_ms;
    c.fixed_ms = std::max(0.0, measured_ms - c.model_ms);
    Stage s;
    s.name = "measured fixed (one-rank pass - stage model)";
    s.layer = stages.empty() ? 0U : stages.back().layer;
    s.axis = Axis::replicated;
    s.fixed_ms = c.fixed_ms;
    stages.push_back(s);
    return c;
}

// Tensor form over all ranks of `c.rates`: per stage each rank's share (split_units over the axis units; slots by
// assign_slots), a barrier + exchange at every join. A resident slot stage on two ranks: the pool kept by rate
// (experts::Residency::by_rates), the barrier = E[max over the ranks] over the hypergeometric count of the touched slots
// rank 0 keeps; rank_bytes and slot-row exchanges use the expected counts. A reduce join sends one partial row per
// input row and rank. More than two ranks: the barrier is the marginal
// upper bound (expected_max_bound) and every join costs detail::join_rounds exchanges in series.
[[nodiscard]] inline Estimate tensor(std::span<const Stage> stages, const Pass& p, const Costs& c) {
    detail::check(stages, c);
    const std::size_t n = c.rates.size();
    const double rows = static_cast<double>(p.rows);
    Estimate e;
    e.form = Form::tensor;
    e.ranks = static_cast<std::uint32_t>(n);
    e.rank_bytes.assign(n, 0.0);
    std::vector<double> seg(n, 0.0);
    double pass_compute = 0.0, pass_link = 0.0;
    for (const auto& s : stages) {
        std::vector<double> frac(n, 1.0), sent(n, 0.0);
        std::vector<double> bytes(n, 0.0);
        if (s.axis == Axis::replicated) {
            for (std::size_t r = 0; r < n; ++r) bytes[r] = detail::alone_bytes(s, p.rows);
        } else if (s.axis == Axis::slots && s.resident && n > 1U) {
            const auto touched = touched_slots(s, p.rows);
            const auto keep = experts::Residency::by_rates(s.pool, c.rates);
            const auto rank_ms = [&](std::size_t r, std::uint32_t x) {
                const double f = static_cast<double>(x) / static_cast<double>(touched);
                const double b = static_cast<double>(x) * s.bytes + (r == 0U ? s.extra_slot_bytes : 0.0) + s.bytes_per_row * rows * f;
                return seg[r] + detail::stage_ms(s, b, s.ms_per_row * rows * f, c.rates[r]);
            };
            if (n == 2U) {
                pass_compute += experts::expected_max2(s.pool, keep.count(0U), touched, [&](std::uint32_t x) { return rank_ms(0U, x); },
                                                       [&](std::uint32_t x) { return rank_ms(1U, x); });
            } else {  // marginal upper bound of the barrier (expert_residency.hpp expected_max_bound)
                std::vector<std::uint32_t> owned(n);
                for (std::size_t r = 0; r < n; ++r) owned[r] = keep.count(static_cast<std::uint32_t>(r));
                pass_compute += experts::expected_max_bound(s.pool, owned, touched,
                                                            [&](std::uint32_t r, std::uint32_t x) { return rank_ms(r, x); });
            }
            std::fill(seg.begin(), seg.end(), 0.0);
            double sent_max = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                const double share = static_cast<double>(keep.count(static_cast<std::uint32_t>(r))) / static_cast<double>(s.pool);
                e.rank_bytes[r] += static_cast<double>(touched) * share * s.bytes + (r == 0U ? s.extra_slot_bytes : 0.0) +
                                   s.bytes_per_row * rows * share;
                if (s.join == Join::slots)
                    sent_max = std::max(sent_max, rows * (static_cast<double>(s.units) * share * s.join_bytes_per_row +
                                                          (r == 0U ? s.extra_join_bytes : 0.0)));
            }
            const bool shares = s.join == Join::slots;
            pass_link += detail::join_ms(n, c, shares ? sent_max : rows * s.join_bytes_per_row, shares);
            if (!exact(s.join)) e.exact = false;
            e.trips += detail::join_rounds(n, c);
            continue;
        } else if (s.axis == Axis::slots) {
            const auto touched = touched_slots(s, p.rows);
            const auto count = assign_slots(touched, s.bytes, s.extra_slot_bytes, c.rates);
            for (std::size_t r = 0; r < n; ++r) {
                frac[r] = static_cast<double>(count[r]) / static_cast<double>(touched);
                bytes[r] = static_cast<double>(count[r]) * s.bytes + (r == 0U ? s.extra_slot_bytes : 0.0) +
                           s.bytes_per_row * rows * frac[r];
                // Slots send the selected slot rows; a reduce sends this rank's partial output instead.
                sent[r] = s.join == Join::reduce ? rows * s.join_bytes_per_row
                    : rows * (static_cast<double>(s.units) * frac[r] * s.join_bytes_per_row + (r == 0U ? s.extra_join_bytes : 0.0));
            }
        } else {
            const auto f = tp::fractions(tp::split_units(s.units, c.rates));
            for (std::size_t r = 0; r < n; ++r) {
                frac[r] = f[r];
                bytes[r] = (s.bytes + s.bytes_per_row * rows) * f[r];
            }
        }
        if (n > 1U && s.join != Join::none && s.axis != Axis::slots) {
            for (std::size_t r = 0; r < n; ++r)
                sent[r] = s.join == Join::gather ? rows * s.join_bytes_per_row * frac[r] : rows * s.join_bytes_per_row;
        }
        for (std::size_t r = 0; r < n; ++r) {
            e.rank_bytes[r] += bytes[r];
            seg[r] += detail::stage_ms(s, bytes[r], s.ms_per_row * rows * frac[r], c.rates[r]);
        }
        if (n > 1U && s.join != Join::none) {
            if (!exact(s.join)) e.exact = false;
            pass_compute += *std::max_element(seg.begin(), seg.end());
            std::fill(seg.begin(), seg.end(), 0.0);
            pass_link += detail::join_ms(n, c, *std::max_element(sent.begin(), sent.end()), s.join == Join::gather || s.join == Join::slots);
            e.trips += detail::join_rounds(n, c);
        }
    }
    pass_compute += *std::max_element(seg.begin(), seg.end());
    const double w = static_cast<double>(std::max(p.windows, 1U));
    e.compute_ms = pass_compute * w;
    e.link_ms = pass_link * w;
    e.ms = e.compute_ms + e.link_ms;
    e.admissible = e.exact || c.allow_fast;
    return e;
}

// Layers form over the first two ranks of `c.rates`: rank 0 runs the stages of layers [0, cut), rank 1 the rest; the
// cut minimises the slower stage (ties: the earliest cut). A row of one stream visits both stages in order; prompt
// windows overlap as a two-stage flow shop: a + b + (windows - 1) x max(a, b) + windows x hop.
[[nodiscard]] inline Estimate layers(std::span<const Stage> stages, const Pass& p, const Costs& c, std::uint32_t pinned_cut = 0U) {
    detail::check(stages, c);
    Estimate e;
    e.form = Form::layers;
    if (c.rates.size() < 2U) { e.admissible = false; return e; }
    e.ranks = 2U;
    const std::uint32_t last = stages.back().layer;
    if (pinned_cut && (pinned_cut <= stages.front().layer || pinned_cut > last)) {
        e.admissible = false;
        return e;
    }
    double best = std::numeric_limits<double>::infinity();
    const auto first_cut = pinned_cut ? pinned_cut : stages.front().layer + 1U;
    const auto last_cut = pinned_cut ? pinned_cut : last;
    for (std::uint32_t cut = first_cut; cut <= last_cut; ++cut) {
        double a = 0.0, b = 0.0;
        for (const auto& s : stages) {
            const double t = detail::stage_ms(s, detail::alone_bytes(s, p.rows), s.ms_per_row * static_cast<double>(p.rows),
                                              c.rates[s.layer < cut ? 0U : 1U]);
            (s.layer < cut ? a : b) += t;
        }
        const double hop = c.link.ms(c.hop_bytes(cut, p.rows));
        const double w = static_cast<double>(std::max(p.windows, 1U));
        const double ms = a + b + (w - 1.0) * std::max(a, b) + w * hop;
        if (std::max(a, b) < best) {
            best = std::max(a, b);
            e.cut = cut;
            e.compute_ms = a + b + (w - 1.0) * std::max(a, b);
            e.link_ms = w * hop;
            e.ms = ms;
            e.trips = 1U;
        }
    }
    if (!std::isfinite(best)) e.admissible = false;  // one layer: nothing to cut
    return e;
}

// Layers form over the first `ranks` ranks of `c.rates` (line order): stage s runs on rank s, every stage holds at least
// one layer. The cuts minimise the slowest stage; ties keep the lexicographically smallest cut set. Prompt windows
// overlap as a flow shop: sum(stages) + (windows - 1) x slowest stage, and the hops add windows x slowest hop plus the
// other hops once. At two ranks every sum has the same terms in the same order as layers(): the same cut and bits.
[[nodiscard]] inline Estimate layers_chain(std::span<const Stage> stages, const Pass& p, const Costs& c, std::uint32_t ranks) {
    detail::check(stages, c);
    Estimate e;
    e.form = Form::layers;
    const std::uint32_t first = stages.front().layer, depth = stages.back().layer - first + 1U;
    if (ranks < 2U || c.rates.size() < ranks || depth < ranks || (!c.hops.empty() && c.hops.size() + 1U < ranks)) {
        e.admissible = false;
        return e;
    }
    e.ranks = ranks;
    std::vector<std::size_t> begin(depth + 1U, stages.size());  // first stage index of each layer offset
    for (std::size_t i = stages.size(); i-- > 0U;) begin[stages[i].layer - first] = i;
    for (std::uint32_t l = depth; l-- > 0U;) begin[l] = std::min(begin[l], begin[l + 1U]);
    // run[r][lo][hi]: rank r's time for layer offsets [lo, hi), added in stage order from zero (the pair's additions).
    const auto run = [&](std::uint32_t r, std::uint32_t lo, std::uint32_t hi) {
        double t = 0.0;
        for (std::size_t i = begin[lo]; i < begin[hi]; ++i)
            t += detail::stage_ms(stages[i], detail::alone_bytes(stages[i], p.rows),
                                  stages[i].ms_per_row * static_cast<double>(p.rows), c.rates[r]);
        return t;
    };
    std::vector<std::vector<std::vector<double>>> cost(ranks);
    for (std::uint32_t r = 0; r < ranks; ++r) {
        cost[r].assign(depth + 1U, std::vector<double>(depth + 1U, 0.0));
        for (std::uint32_t lo = 0; lo < depth; ++lo)
            for (std::uint32_t hi = lo + 1U; hi <= depth; ++hi) cost[r][lo][hi] = run(r, lo, hi);
    }
    constexpr double inf = std::numeric_limits<double>::infinity();
    // tail[s][l]: the smallest possible slowest stage when stages s.. cover layer offsets [l, depth).
    std::vector<std::vector<double>> tail(ranks + 1U, std::vector<double>(depth + 1U, inf));
    tail[ranks][depth] = 0.0;
    for (std::uint32_t s = ranks; s-- > 0U;)
        for (std::uint32_t l = 0; l < depth; ++l)
            for (std::uint32_t k = l + 1U; k <= depth; ++k)
                tail[s][l] = std::min(tail[s][l], std::max(cost[s][l][k], tail[s + 1U][k]));
    const double bound = tail[0][0];
    if (!std::isfinite(bound)) { e.admissible = false; return e; }
    std::vector<double> t(ranks, 0.0);
    std::uint32_t lo = 0;
    for (std::uint32_t s = 0; s < ranks; ++s) {
        std::uint32_t hi = lo + 1U;
        while (!(cost[s][lo][hi] <= bound && tail[s + 1U][hi] <= bound)) ++hi;  // the earliest cut that keeps the bound
        t[s] = cost[s][lo][hi];
        if (s + 1U < ranks) e.cuts.push_back(first + hi);
        lo = hi;
    }
    e.cut = e.cuts.front();
    const double w = static_cast<double>(std::max(p.windows, 1U));
    double sum = t[0], slowest = t[0];
    for (std::uint32_t s = 1; s < ranks; ++s) { sum += t[s]; slowest = std::max(slowest, t[s]); }
    double hop_sum = 0.0, hop_max = 0.0;
    for (std::uint32_t b = 0; b + 1U < ranks; ++b) {
        const double hop = (c.hops.empty() ? c.link : c.hops[b]).ms(c.hop_bytes(e.cuts[b], p.rows));
        hop_sum += hop;
        hop_max = std::max(hop_max, hop);
    }
    e.compute_ms = sum + (w - 1.0) * slowest;
    e.link_ms = w * hop_max + (hop_sum - hop_max);
    e.ms = e.compute_ms + e.link_ms;
    e.trips = ranks - 1U;
    return e;
}

// Grouped form (hybrid): contiguous layer stages on a line of GROUPS, every group a tensor split over its own ranks.
// One group of all ranks is the tensor form, groups of one rank are the layers form; in between a join stays inside
// its group (two ranks: one exchange) and only the residual row crosses between groups, which is what a ring or line
// of more than three nodes needs: a join over the whole ring would relay through neighbours at every join.
// A group of three or more ranks that is not the whole cluster is priced as a mesh in series, and a seam as one hop of
// `c.link` to the next group: callers with another link graph inside a group price that group themselves.
// groups[g] = {first layer of the next group (the last: one past the last layer), ranks of the group in c.rates}.
struct Group {
    std::uint32_t end = 0;
    std::vector<std::uint32_t> ranks;
};
[[nodiscard]] inline Estimate grouped(std::span<const Stage> stages, const Pass& p, const Costs& c, std::span<const Group> groups) {
    detail::check(stages, c);
    if (groups.empty()) throw std::invalid_argument("split: no group");
    Estimate e;
    e.form = groups.size() == 1U ? Form::tensor : Form::layers;
    e.rank_bytes.assign(c.rates.size(), 0.0);
    std::vector<bool> used(c.rates.size(), false);
    const Pass one{p.regime, p.rows, 1U};
    const double w = static_cast<double>(std::max(p.windows, 1U));
    double sum = 0.0, link = 0.0, slow_compute = 0.0, slow_link = 0.0;  // slow_*: the group with the longest pass
    std::size_t at = 0;
    std::uint32_t ranks = 0;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const auto& group = groups[g];
        std::size_t stop = at;
        while (stop < stages.size() && stages[stop].layer < group.end) ++stop;
        if (stop == at || group.ranks.empty()) throw std::invalid_argument("split: every group needs layers and ranks");
        Costs sub{{}, c.link, 0.0, c.allow_fast, c.split_weights};
        if (group.ranks.size() == c.rates.size()) { sub.join_rounds = c.join_rounds; sub.join_relay = c.join_relay; }
        for (const auto r : group.ranks) {
            if (r >= c.rates.size() || used[r]) throw std::invalid_argument("split: a group rank is outside the ranks or used twice");
            used[r] = true;
            sub.rates.push_back(c.rates[r]);
        }
        const auto t = tensor(stages.subspan(at, stop - at), one, sub);
        if (!t.exact) e.exact = false;
        for (std::size_t i = 0; i < group.ranks.size(); ++i) e.rank_bytes[group.ranks[i]] = t.rank_bytes[i];
        sum += t.compute_ms;
        if (t.compute_ms + t.link_ms > slow_compute + slow_link) { slow_compute = t.compute_ms; slow_link = t.link_ms; }
        link += t.link_ms;
        e.trips += t.trips;
        ranks += static_cast<std::uint32_t>(group.ranks.size());
        if (g + 1U < groups.size()) e.cuts.push_back(group.end);
        at = stop;
    }
    if (at != stages.size()) throw std::invalid_argument("split: the groups do not cover every layer");
    e.ranks = ranks;
    if (groups.size() == 1U) {  // the tensor form: its own totals
        e.compute_ms = sum * w;
        e.link_ms = link * w;
    } else {
        e.cut = e.cuts.front();
        e.compute_ms = sum + (w - 1.0) * slow_compute;
        if (!c.cut_aware()) {
            const double hop = c.link.ms(c.hop_bytes_per_row * static_cast<double>(p.rows));
            const double seams = static_cast<double>(groups.size() - 1U);
            e.link_ms = link + (w - 1.0) * slow_link + w * hop + (seams - 1.0) * hop;
        } else {  // every seam once, then the slowest seam for each further window (the same sum when the hops are equal)
            double hop_sum = 0.0, hop_max = 0.0;
            for (const auto cut : e.cuts) {
                const double hop = c.link.ms(c.hop_bytes(cut, p.rows));
                hop_sum += hop;
                hop_max = std::max(hop_max, hop);
            }
            e.link_ms = link + (w - 1.0) * slow_link + hop_sum + (w - 1.0) * hop_max;
        }
        e.trips += static_cast<std::uint32_t>(groups.size() - 1U);
    }
    e.ms = e.compute_ms + e.link_ms;
    e.admissible = e.exact || c.allow_fast;
    return e;
}

struct Plan {
    Estimate chosen;
    Estimate single, layers, tensor;
    std::uint32_t single_rank = 0;
};
// Every admissible form for this pass; the fastest wins, a tie keeps the simpler form (single, then layers).
[[nodiscard]] inline Plan plan(std::span<const Stage> stages, const Pass& p, const Costs& c) {
    detail::check(stages, c);
    Plan out;
    out.single.form = Form::single;
    out.single.ms = std::numeric_limits<double>::infinity();
    out.single.admissible = !c.split_weights || c.rates.size() == 1U;
    for (std::size_t r = 0; r < c.rates.size(); ++r) {
        const double ms = single_pass_ms(stages, p, c.rates[r]) * static_cast<double>(std::max(p.windows, 1U));
        if (ms < out.single.ms) {
            out.single.ms = out.single.compute_ms = ms;
            out.single_rank = static_cast<std::uint32_t>(r);
        }
    }
    out.layers = layers(stages, p, c);
    // More than two ranks: a longer line wins only when it is strictly faster (two ranks: the pair estimate, untouched).
    for (std::uint32_t k = 3; k <= c.rates.size(); ++k) {
        const auto chain = layers_chain(stages, p, c, k);
        if (chain.admissible && (!out.layers.admissible || chain.ms < out.layers.ms)) out.layers = chain;
    }
    out.tensor = tensor(stages, p, c);
    out.chosen = out.single;
    if (!out.single.admissible) out.chosen.ms = std::numeric_limits<double>::infinity();  // split weights: any multi-rank form wins
    if (c.rates.size() > 1U) {
        if (out.layers.admissible && out.layers.ms < out.chosen.ms) out.chosen = out.layers;
        if (out.tensor.admissible && out.tensor.ms < out.chosen.ms) out.chosen = out.tensor;
    }
    return out;
}

// A dense trunk as the exact column-split binding knows it: per layer one stage of `bytes_per_layer` on `units` column
// units, then `gathers_per_layer` all-gathers of `gather_bytes_per_row` each; then `tail_joins` picks (argmax) after the
// head. Any engine whose TP decode is "every projection split by columns, an all-gather after each" describes itself so.
[[nodiscard]] inline std::vector<Stage> uniform_layers(std::uint32_t layers, double bytes_per_layer, std::uint32_t units,
                                                       std::uint32_t gathers_per_layer, double gather_bytes_per_row,
                                                       std::uint32_t tail_joins) {
    if (layers == 0U || units == 0U || gathers_per_layer == 0U) throw std::invalid_argument("split: uniform trunk needs layers, units, gathers");
    std::vector<Stage> s;
    s.reserve(static_cast<std::size_t>(layers) * gathers_per_layer + tail_joins);
    for (std::uint32_t l = 0; l < layers; ++l)
        for (std::uint32_t g = 0; g < gathers_per_layer; ++g) {
            Stage st;
            st.name = "trunk";
            st.layer = l;
            st.axis = Axis::columns;
            st.units = units;
            st.bytes = g == 0U ? bytes_per_layer : 0.0;
            st.join = Join::gather;
            st.join_bytes_per_row = gather_bytes_per_row;
            s.push_back(st);
        }
    for (std::uint32_t t = 0; t < tail_joins; ++t) {
        Stage st;
        st.name = "pick";
        st.layer = layers - 1U;
        st.axis = Axis::vocab;
        st.units = units;
        st.join = Join::pick;
        s.push_back(st);
    }
    return s;
}

}  // namespace strix::pair::split
