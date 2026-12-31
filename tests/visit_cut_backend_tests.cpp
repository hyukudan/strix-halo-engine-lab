// Backend wiring of the visit cut, host only (nothing runs on a GPU):
//   switches   STRIX_VISIT_CUT / STRIX_PERSISTENT_VISIT resolve default OFF, accept boolean spellings; a site needs
//              the switch, decode (not prefill) and bound rows; the persistent visit is chosen only with both costs
//              measured and a launch dearer than a barrier.
//   recipe     a CUDA recipe in the launch order of a served decode visit (readout, norm, projections, glue, KV store,
//              attention core, finite check, gate, output projection, round, convolution, add, readout, norm, router,
//              route, plan, expert gate/up, activation, expert down, combine, convolution, add): launches per visit
//              today, the cut's target (one per matrix stage plus kept transfers), and the recipe after the cut is
//              consumed: with no fused body the compiled program is the incumbent one, node for node; with a fused
//              body per group every group is one launch at its place and the members keep their launch order.
//   window     the decode-window convolution of site conv_window (a thread per channel: rows in order, the store's
//              residual add, then that channel's history commit) against the split chain it replaces (tape copy,
//              row-owned convolution, history commit, residual add), on the shared scalar functions of
//              core/short_convolution.hpp: tape, history and sum bits, sum in place on the residual included
//              (order and aliasing; infinities, denormals and signed zeros, no NaN operands on the host).
//   tails      the two tail sites (attention_tail: gate + output projection + round + window, per tile of sixteen
//              channels; moe_tail: combine + window, per channel) against the split chain, with a producer that is a
//              pure function of its operands: output rows, tape, history and sum bits, sum in place on the residual
//              included; the admission of both launches (shape, alignment, aliasing) and of the persistent phase; the
//              launches of each segment at the three levels (split chain, conv_window, tail) and of the persistent
//              segment.
#include "core/short_convolution.hpp"
#include "cuda/core/dense/bf16_rows_tail.hpp"
#include "cuda/core/dense/bf16_rows_join.hpp"
#include "cuda/core/dense/controller_block_cuda_plan.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "exec/cuda_program_recipe.hpp"
#include "cuda/core/visit_barrier.cuh"
#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/grouped_rows.hpp"
#include "exec/visit_cut_switch.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace strix::exec;
namespace graph = strix::graph;
namespace conv = strix::core::causal_conv;

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("visit cut backend: FAIL %s\n", what);
    ++failures;
}

void switches() {
    namespace cut = visit_cut;
    check(!cut::kDefault && !cut::resolve(nullptr).on && !cut::resolve("").on, "default is off");
    check(cut::resolve("1").on && cut::resolve("1").from_env, "1 enables");
    check(!cut::resolve("0").on && cut::resolve("0").from_env, "0 is an explicit off");
    for (const char* value : {"true", "on", "yes", "ON"})
        check(cut::resolve(value).on && cut::resolve(value).from_env, "boolean enables explicitly");
    for (const char* value : {"false", "off", "no", "OFF"})
        check(!cut::resolve(value).on && cut::resolve(value).from_env, "boolean disables explicitly");
    for (const char* other : {"2", "11", " 1", "true "})
        check(!cut::resolve(other).on && !cut::resolve(other).from_env, "other values keep the default");
    check(cut::admitted(true, false, true) && !cut::admitted(false, false, true) && !cut::admitted(true, true, true) &&
              !cut::admitted(true, false, false), "site admission: switch, decode, bound rows");
    check(!cut::window_rows(0) && !cut::window_rows(1) && cut::window_rows(2) && cut::window_rows(4) &&
              cut::window_rows(cut::kWindowMaxRows) && !cut::window_rows(cut::kWindowMaxRows + 1U), "window rows");
    check(!cut::persistent_chosen(cut::resolve_persistent(nullptr, "9", "1")), "persistent: off by default");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", nullptr, nullptr)), "persistent: unmeasured, not chosen");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", "5", nullptr)), "persistent: barrier unmeasured");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", "1.5", "1.5")), "persistent: equal costs, not chosen");
    check(!cut::persistent_chosen(cut::resolve_persistent("1", "1.2", "2.5")), "persistent: dearer barrier");
    check(cut::persistent_chosen(cut::resolve_persistent("1", "6.5", "1.1")), "persistent: dearer launch chosen");
    check(cut::parse_cost("abc") == 0.0 && cut::parse_cost("-1") == 0.0 && cut::parse_cost("3x") == 0.0 &&
              cut::parse_cost("2.5") == 2.5, "cost parse");
}

KernelBinding leaf(std::string_view identity) {
    KernelBinding binding;
    binding.fn = +[](std::span<const std::byte>, const Grid&, void*) {};
    binding.identity = binding.exact_identity = std::string(identity);
    binding.grid = {{1U, 1U, 1U}, {32U, 1U, 1U}, 0U};
    binding.predicted.launches = 1U;
    binding.pdl = {PdlWait::before_step_io, PdlOptOut::none};
    return binding;
}

struct Stage {
    std::string_view identity;
    std::optional<graph::Op> anchor;
};

// One served decode visit on CUDA at more than one row, in launch order.
constexpr std::array kVisit{
    Stage{"readout", {}},        Stage{"norm", {}},          Stage{"qkv", graph::Op::linear},
    Stage{"glue", {}},           Stage{"kv_store", {}},      Stage{"flash", graph::Op::attend},
    Stage{"finite", {}},         Stage{"gate", {}},          Stage{"wo", graph::Op::linear},
    Stage{"round", {}},          Stage{"conv", {}},          Stage{"add", {}},
    Stage{"readout", {}},        Stage{"norm", {}},          Stage{"router", graph::Op::linear},
    Stage{"route", {}},          Stage{"plan", {}},          Stage{"gate_up", graph::Op::linear},
    Stage{"activation", {}},     Stage{"down", graph::Op::linear},
    Stage{"combine", {}},        Stage{"conv", {}},          Stage{"add", {}},
};
constexpr std::uint32_t kVisits = 3U, kAnchors = 6U;

CudaProgramRecipe visits(std::vector<float>& tape) {
    CudaProgramRecipe recipe;
    recipe.stage("flags");
    recipe.clear({tape.data(), sizeof(float), 0});
    for (std::uint32_t v = 0; v < kVisits; ++v) {
        recipe.visit(static_cast<std::int32_t>(v));
        for (const auto& stage : kVisit) {
            recipe.stage(stage.identity);
            if (stage.identity == "conv") recipe.copy(CudaNodeKind::copy_d2d, {tape.data() + 1, tape.data(), sizeof(float)});
            if (stage.anchor) recipe.declare(*stage.anchor);
            recipe.kernel(leaf(stage.identity));
        }
    }
    recipe.visit(-1);
    recipe.stage("head");
    recipe.declare(graph::Op::head);
    recipe.kernel(leaf("head"));
    recipe.copy(CudaNodeKind::copy_d2h_pinned, {tape.data() + 2, tape.data(), sizeof(float)});
    return recipe;
}

constexpr auto undeclared = [](std::string_view) { return std::pair<graph::Op, std::string_view>{graph::Op::elementwise, {}}; };

void recipe() {
    std::vector<float> tape(4U);
    const auto incumbent = visits(tape);
    const auto before = incumbent.compile(ProgramKey{}, CudaReadback::executor);
    const auto cut = incumbent.visit_cut(undeclared);
    const auto kernels = static_cast<std::uint32_t>(kVisit.size());
    constexpr std::uint32_t kCopies = 2U;  // the two tape copies of a visit
    check(cut.kernels_before(1) == kernels + kCopies, "nodes of a visit today");
    // Target: one launch per matrix stage plus the kept nodes. Nothing moves across a tape copy, so the row work
    // before it (the round, the combine) keeps its launch; the convolution and the add after it join the next stage.
    check(cut.kernels_after(1) == kAnchors + kCopies + 2U, "nodes of a visit after the cut");
    check(cut_order(cut).size() == incumbent.size(), "cut covers every node");
    {
        const auto order = cut_order(cut);
        bool identity = true;
        for (std::uint32_t i = 0; i < order.size(); ++i) identity = identity && order[i] == i;
        check(identity, "launch order unchanged");
    }
    std::uint32_t in_visit = 0;
    for (const auto& group : cut.groups) in_visit += group.layer == 1 ? 1U : 0U;
    check(in_visit == kAnchors, "one group per matrix stage");

    // No fused body: the recipe replays to the incumbent program.
    auto replay = visits(tape);
    const auto none = replay.apply_visit_cut(cut, [](const CudaCutMembers&) { return std::optional<KernelBinding>{}; });
    check(none.fused == 0U && none.launches_after == none.launches_before && none.groups == cut.groups.size(),
          "no fused body keeps every launch");
    const auto same = replay.compile(ProgramKey{}, CudaReadback::executor);
    bool equal = same.program.launches.size() == before.program.launches.size() &&
                 same.binding.nodes.size() == before.binding.nodes.size();
    for (std::size_t i = 0; equal && i < before.program.launches.size(); ++i) {
        const auto& a = same.program.launches[i];
        const auto& b = before.program.launches[i];
        equal = a.identity == b.identity && a.chain_identity == b.chain_identity && a.kernels == b.kernels &&
                same.binding.nodes[i].kind == before.binding.nodes[i].kind &&
                same.binding.nodes[i].after == before.binding.nodes[i].after;
    }
    check(equal, "replayed recipe compiles to the incumbent program");

    // A fused body for every group: one launch per group, members in launch order.
    auto fused = visits(tape);
    std::uint32_t offered = 0;
    const auto all = fused.apply_visit_cut(cut, [&](const CudaCutMembers& members) {
        ++offered;
        std::string chain;
        for (const auto* p : members.prologue) chain += p->identity + ">";
        chain += "[" + members.anchor->identity + "]";
        for (const auto* e : members.epilogue) chain += ">" + e->identity;
        auto binding = leaf("fused:" + chain);
        return std::optional<KernelBinding>(std::move(binding));
    });
    check(all.fused == offered && all.launches_after == all.launches_target, "every offered group is one launch");
    check(all.launches_before == incumbent.size() && all.launches_after == fused.size(), "node counts");
    const auto program = fused.compile(ProgramKey{}, CudaReadback::executor);
    check(program.program.launches.size() == all.launches_after, "compiled nodes after the cut");
    bool seen_first = false;
    for (const auto& launch : program.program.launches) {
        if (launch.identity == "fused:readout>norm>[qkv]") seen_first = true;
        check(launch.identity.find("fused:") != 0U || launch.kernels == 1U, "a fused group is one kernel");
    }
    check(seen_first, "readout and norm join the projection as its prologue, in order");
    bool crossing = false;
    for (const auto& launch : program.program.launches)
        crossing = crossing || launch.identity == "fused:conv>add>readout>norm>[qkv]";
    check(crossing, "the tail of a visit joins the next visit's first matrix stage");
    std::printf("visit cut backend: visit launches today=%u target=%u; step %u -> %u (fused bodies for all groups)\n",
                cut.kernels_before(1), cut.kernels_after(1), all.launches_before, all.launches_after);

    // The persistent visit: only on SM120, only with the measured launch dearer than the measured barrier; the
    // visits with a kept launch (the tape copies here) stay as launches.
    {
        namespace sw = visit_cut;
        using strix::device::ArchMask;
        const auto measured = sw::resolve_persistent("1", "6.0", "1.0");
        check(!plan_persistent_visits(cut, persistent_visit_policy(sw::resolve_persistent(nullptr, "6", "1"),
                                                                 ArchMask::sm120)).chosen, "persistent: switch off");
        check(!plan_persistent_visits(cut, persistent_visit_policy(sw::resolve_persistent("1", nullptr, nullptr),
                                                                 ArchMask::sm120)).chosen, "persistent: unmeasured");
        check(!plan_persistent_visits(cut, persistent_visit_policy(measured, ArchMask::gfx1151)).chosen,
              "persistent: never on gfx1151");
        const auto broken = plan_persistent_visits(cut, persistent_visit_policy(measured, ArchMask::sm120));
        check(!broken.chosen && broken.visits.empty(), "persistent: a visit with a kept launch is excluded");
        CudaProgramRecipe plain;
        for (std::uint32_t v = 0; v < 3U; ++v) {
            plain.visit(static_cast<std::int32_t>(v));
            for (const auto& stage : kVisit) {
                if (stage.anchor) plain.declare(*stage.anchor);
                plain.kernel(leaf(stage.identity));
            }
        }
        // The last visit's tail has no matrix stage to join here, so that visit keeps its launches.
        const auto plain_cut = plain.visit_cut(undeclared);
        const auto chosen = plan_persistent_visits(plain_cut, persistent_visit_policy(measured, ArchMask::sm120));
        check(chosen.chosen && chosen.visits.size() == 2U && chosen.visits[0].phases.size() == kAnchors &&
                  chosen.visits[0].barriers == kAnchors - 1U, "persistent: phases are the cut groups of a visit");
    }

    // A cut of another recipe is refused.
    CudaProgramRecipe other;
    other.kernel(leaf("x"));
    bool threw = false;
    try {
        (void)other.apply_visit_cut(cut, [](const CudaCutMembers&) { return std::optional<KernelBinding>{}; });
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a foreign cut is refused");
}

std::uint32_t bits(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> values(std::size_t count, std::uint32_t seed) {
    std::vector<float> out(count);
    std::uint32_t state = seed;
    for (auto& v : out) {
        state = state * 1664525U + 1013904223U;
        v = static_cast<float>(static_cast<int>(state >> 16) - 32768) / 4096.0F;
        const auto pick = state % 61U;
        std::uint32_t special = 0;
        // No NaN inputs here: with two NaN operands a host compiler may pick either payload per loop, which says
        // nothing about the kernels. The device fixture (visit_cut_cuda_fixture.cu) carries NaNs of several payloads.
        if (pick == 2U) special = 0x7F800000U;
        else if (pick == 3U) special = state & 0x007FFFFFU;
        else if (pick == 4U) special = 0x80000000U;
        else continue;
        std::memcpy(&v, &special, sizeof(special));
    }
    return out;
}

struct Images {
    std::vector<float> tape, history, sum;
};

float convolved(const strix::core::ShortConvolution& plan, const std::vector<float>& input,
                const std::vector<float>& weights, const std::vector<float>& history, std::size_t row,
                std::size_t channel) {
    using Ops = conv::OrderedOps;
    const auto sample = [&](std::size_t lag) {
        if (lag <= row) return input[(row - lag) * plan.channels + channel];
        return history[(plan.taps - 1 - (lag - row)) * plan.channels + channel];
    };
    const auto weight = [&](std::size_t lag) { return weights[lag * plan.channels + channel]; };
    const float sum = conv::weighted_taps<true, false, Ops>(plan.taps, sample, weight);
    return conv::round_output(conv::epilogue<Ops>(plan, sum, input[row * plan.channels + channel]));
}

float added(float value, float carry, bool convolution_first, bool round_sum) {
    const float sum = convolution_first ? conv::OrderedOps::add(value, carry) : conv::OrderedOps::add(carry, value);
    return round_sum ? conv::round_output(sum) : sum;
}

// rows x channels; `in_place`: the sum overwrites the residual image.
Images run(bool window, std::size_t rows, bool residual, bool in_place, bool convolution_first, bool round_sum) {
    const strix::core::ShortConvolution plan{37U, 4U, 0U, 1.0F, 2.0F};
    const auto elements = rows * plan.channels;
    const auto input = values(elements, 5U + static_cast<std::uint32_t>(rows));
    const auto weights = values(plan.taps * plan.channels, 17U);
    auto history = values((plan.taps - 1U) * plan.channels, 29U);
    auto carry = values(elements, 43U);
    std::vector<float> tape(elements, -1.0F), sum(elements, -2.0F);
    auto& out = residual && in_place ? carry : sum;
    if (window) {
        for (std::size_t channel = 0; channel < plan.channels; ++channel) {
            for (std::size_t row = 0; row < rows; ++row) {
                const auto index = row * plan.channels + channel;
                const float value = convolved(plan, input, weights, history, row, channel);
                tape[index] = input[index];
                out[index] = residual ? added(value, carry[index], convolution_first, round_sum) : value;
            }
            conv::commit_history(plan.taps - 1, rows, plan.channels, channel, history.data(), input.data(),
                                 history.data());
        }
    } else {
        tape = input;
        std::vector<float> scratch(elements);
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t channel = 0; channel < plan.channels; ++channel)
                scratch[row * plan.channels + channel] = convolved(plan, input, weights, history, row, channel);
        for (std::size_t channel = 0; channel < plan.channels; ++channel)
            conv::commit_history(plan.taps - 1, rows, plan.channels, channel, history.data(), input.data(),
                                 history.data());
        for (std::size_t i = 0; i < elements; ++i)
            out[i] = residual ? added(scratch[i], carry[i], convolution_first, round_sum) : scratch[i];
    }
    return {std::move(tape), std::move(history), std::move(out)};
}

void window() {
    unsigned cases = 0;
    for (const std::size_t rows : {2U, 3U, 4U, 5U, 8U, 64U}) {
        for (unsigned form = 0; form < 9U; ++form) {
            const bool residual = form != 0U, in_place = (form & 1U) != 0U, first = form >= 5U, round = form % 3U == 0U;
            const auto split = run(false, rows, residual, in_place, first, round);
            const auto fused = run(true, rows, residual, in_place, first, round);
            check(same_bits(split.tape, fused.tape) && same_bits(split.history, fused.history) &&
                      same_bits(split.sum, fused.sum), "window bits equal the split chain");
            ++cases;
        }
    }
    check(bits(added(1.0F, 2.0F, true, false)) == bits(3.0F), "add");
    std::printf("visit cut backend: window convolution, %u cases bit-identical to the split chain\n", cases);
}

// A producer whose rows feed the window: element (row, channel) is a pure function of the operands (the gated
// projection of the attention tail, the combine of the MoE tail). Here: a rounded weighted sum of two operand rows.
float produced(const std::vector<float>& a, const std::vector<float>& b, std::size_t index) {
    return conv::round_output(conv::OrderedOps::add(conv::OrderedOps::mul(a[index], 0.75F), b[index]));
}

struct TailImages {
    std::vector<float> rows, tape, history, sum;
};

// order 0: the split chain (producer launch, tape copy, row-owned convolution, commit, add). order 1: per tile of
// `tile` channels, every row of the tile is produced, then each channel convolves its rows (attention_tail; tile = the
// whole width with one channel per step is moe_tail: order 2).
TailImages tail(unsigned order, std::size_t rows, bool residual, bool in_place, bool convolution_first, bool round_sum) {
    const strix::core::ShortConvolution plan{48U, 4U, 0U, 1.0F, 2.0F};
    constexpr std::size_t tile = 16U;
    const auto elements = rows * plan.channels;
    const auto a = values(elements, 71U + static_cast<std::uint32_t>(rows)), b = values(elements, 83U);
    const auto weights = values(plan.taps * plan.channels, 17U);
    auto history = values((plan.taps - 1U) * plan.channels, 29U);
    auto carry = values(elements, 43U);
    std::vector<float> made(elements, -3.0F), tape(elements, -1.0F), sum(elements, -2.0F);
    auto& out = residual && in_place ? carry : sum;
    const auto channel_tail = [&](std::size_t channel) {
        for (std::size_t row = 0; row < rows; ++row) {
            const auto index = row * plan.channels + channel;
            const float value = convolved(plan, made, weights, history, row, channel);
            tape[index] = made[index];
            out[index] = residual ? added(value, carry[index], convolution_first, round_sum) : value;
        }
        conv::commit_history(plan.taps - 1, rows, plan.channels, channel, history.data(), made.data(), history.data());
    };
    if (order == 0U) {
        for (std::size_t i = 0; i < elements; ++i) made[i] = produced(a, b, i);
        tape = made;
        std::vector<float> scratch(elements);
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t channel = 0; channel < plan.channels; ++channel)
                scratch[row * plan.channels + channel] = convolved(plan, made, weights, history, row, channel);
        for (std::size_t channel = 0; channel < plan.channels; ++channel)
            conv::commit_history(plan.taps - 1, rows, plan.channels, channel, history.data(), made.data(),
                                 history.data());
        for (std::size_t i = 0; i < elements; ++i)
            out[i] = residual ? added(scratch[i], carry[i], convolution_first, round_sum) : scratch[i];
    } else if (order == 1U) {
        for (std::size_t first = 0; first < plan.channels; first += tile) {
            for (std::size_t row = 0; row < rows; ++row)
                for (std::size_t channel = first; channel < first + tile; ++channel)
                    made[row * plan.channels + channel] = produced(a, b, row * plan.channels + channel);
            for (std::size_t channel = first; channel < first + tile; ++channel) channel_tail(channel);
        }
    } else {
        for (std::size_t channel = 0; channel < plan.channels; ++channel) {
            for (std::size_t row = 0; row < rows; ++row)
                made[row * plan.channels + channel] = produced(a, b, row * plan.channels + channel);
            channel_tail(channel);
        }
    }
    return {std::move(made), std::move(tape), std::move(history), std::move(out)};
}

void tails() {
    namespace cut = visit_cut;
    unsigned cases = 0;
    for (const std::size_t rows : {2U, 3U, 4U, 8U}) {
        for (unsigned form = 0; form < 9U; ++form) {
            const bool residual = form != 0U, in_place = (form & 1U) != 0U, first = form >= 5U, round = form % 3U == 0U;
            const auto split = tail(0U, rows, residual, in_place, first, round);
            for (const unsigned order : {1U, 2U}) {
                const auto fused = tail(order, rows, residual, in_place, first, round);
                check(same_bits(split.rows, fused.rows) && same_bits(split.tape, fused.tape) &&
                          same_bits(split.history, fused.history) && same_bits(split.sum, fused.sum),
                      "tail bits equal the split chain");
                ++cases;
            }
        }
    }
    std::printf("visit cut backend: tail sites, %u cases bit-identical to the split chain\n", cases);

    // Launches per segment: split chain, conv_window alone, tail site.
    using Level = cut::TailLevel;
    check(cut::attention_tail_launches(Level::split, true, true) == 7U &&
              cut::attention_tail_launches(Level::split, true, false) == 6U &&
              cut::attention_tail_launches(Level::split, false, true) == 6U &&
              cut::attention_tail_launches(Level::window, true, true) == 4U &&
              cut::attention_tail_launches(Level::tail, true, true) == 1U, "attention tail launches 7 -> 4 -> 1");
    check(cut::moe_tail_launches(Level::split, true) == 5U && cut::moe_tail_launches(Level::split, false) == 4U &&
              cut::moe_tail_launches(Level::window, true) == 2U && cut::moe_tail_launches(Level::tail, true) == 1U,
          "MoE tail launches 5 -> 2 -> 1");
    check(cut::persistent_segment_launches(false) == 2U && cut::persistent_segment_launches(true) == 1U,
          "persistent segment: tail + read/norm as one launch");
    check(!cut::tail_rows(1) && cut::tail_rows(2) && cut::tail_rows(cut::kTailMaxRows) &&
              !cut::tail_rows(cut::kTailMaxRows + 1U) && cut::kTailMaxRows == strix::cuda_core::kBf16TailMaxRows,
          "tail rows: one CTA of the rows tile");

    // Admission of the projection tail: 4 rows, K = 64, 32 outputs, 4 taps.
    constexpr unsigned rows = 4U, in = 64U, out = 128U, taps = 4U;
    alignas(16) static std::uint16_t weights[out * in];
    alignas(16) static float attended[rows * in], logits[rows * in], output[rows * out], lag[taps * out],
        history[(taps - 1U) * out], tape[rows * out], sum[rows * out], carry[rows * out];
    const strix::core::ShortConvolution plan{out, taps, 0U, 1.0F, 2.0F};
    using Site = strix::cuda_core::Bf16GatedTailRows;
    const Site good{weights, in, out, rows, attended, logits, output, plan, lag, history, tape, sum, carry,
                    true, false, true, nullptr};
    const auto admits = [](const Site& site) { return strix::cuda_core::bf16_gated_tail_rows_admits(site); };
    check(admits(good), "tail: admitted");
    const auto with = [&](auto change) {
        Site site = good;
        change(site);
        return admits(site);
    };
    check(with([](Site& s) { s.tape = nullptr; }) && with([](Site& s) { s.residual = nullptr; }) &&
              with([](Site& s) { s.residual = s.tail_output; }), "tail: no tape, no residual, sum on the residual");
    check(!with([](Site& s) { s.rows = 1U; }) && !with([](Site& s) { s.rows = 33U; }), "tail: 2..32 rows");
    {
        // 9..32 rows: the CTA holds 8 * NT rows (NT = 2..4). Its own operands (ranges grow with the rows).
        constexpr unsigned tall = 32U;
        alignas(16) static std::uint16_t w2[out * in];
        alignas(16) static float a2[tall * in], l2[tall * in], o2[tall * out], lag2[taps * out],
            h2[(taps - 1U) * out], t2[tall * out], s2[tall * out], c2[tall * out];
        for (const unsigned n : {9U, 16U, 17U, 24U, 25U, 32U}) {
            const Site site{w2, in, out, n, a2, l2, o2, plan, lag2, h2, t2, s2, c2, true, false, true, nullptr};
            check(admits(site), "tail: admitted at 9..32 rows");
        }
    }
    alignas(16) static std::uint16_t image[rows * in];
    check(with([](Site& s) { s.attended = nullptr; s.attended_image = image; }) &&
              !with([](Site& s) { s.attended_image = image; }) && !with([](Site& s) { s.attended = nullptr; }) &&
              !with([](Site& s) { s.round_convolution = false; }), "tail: one gate input, rounded convolution");
    check(!with([](Site& s) { s.in = 48U; }) && !with([](Site& s) { s.out = 24U; }) &&
              !with([](Site& s) { s.plan.channels = 16U; }) && !with([](Site& s) { s.plan.dynamic_groups = 2U; }),
          "tail: tile shape and plan");
    check(!with([](Site& s) { s.weights = reinterpret_cast<const std::uint16_t*>(
                                  reinterpret_cast<const char*>(s.weights) + 2); }), "tail: weight alignment");
    check(!with([](Site& s) { s.tail_output = s.output; }) && !with([](Site& s) { s.tape = s.output; }) &&
              !with([](Site& s) { s.tape = s.tail_output; }) && !with([&](Site& s) { s.residual = s.output; }) &&
              !with([&](Site& s) { s.residual = s.tail_output + 1; }) &&
              !with([&](Site& s) { s.tail_output = const_cast<float*>(s.attended); }) &&
              !with([&](Site& s) { s.tape = const_cast<float*>(s.gate_logits); }) &&
              !with([&](Site& s) { s.history = s.tail_output; }), "tail: aliasing");

    // Admission of the persistent phase: the read + norm of the rows the tail stores.
    namespace mix = strix::core::residual_mix;
    alignas(16) static float block[rows * out], queries[out], raw[rows * out], normalized[rows * out];
    alignas(16) static std::uint16_t gain[out];
    static unsigned long long barrier[2];
    strix::cuda_core::Bf16TailReadNorm phase{};
    const std::array<mix::ConstRows, 1> previous{mix::ConstRows(block)};
    const std::array<mix::MutableRows, 1> raws{mix::MutableRows(raw)}, norms{mix::MutableRows(normalized)};
    const std::array<const std::uint16_t*, 1> gains{gain};
    const bool bound = mix::bind_residual_read_norm(phase.transition, previous, mix::ConstRows(sum),
                                                    mix::ConstRows(queries), raws, norms, gains, out, 1e-6F, 1e-6F, rows);
    check(bound, "persistent phase: binds");
    check(!strix::cuda_core::bf16_tail_read_norm_admits(good, phase), "persistent phase: needs barrier words");
    phase.barrier = barrier;
    check(strix::cuda_core::bf16_tail_read_norm_admits(good, phase), "persistent phase: admitted");
    check(!strix::cuda_core::bf16_tail_read_norm_admits(Site{}, phase), "persistent phase: needs an admitted tail");
    check(strix::cuda_core::kBf16TailReadNormMaxRows == 8U, "persistent phase: the one-tile CTA");
    {
        namespace barrier_words = strix::cuda::core::visit_barrier;
        static unsigned long long other[2];
        // Epoch-tagged counts: a launch never counts what another launch left on a word.
        using barrier_words::counted;
        using barrier_words::tagged;
        check(counted(0ULL, 7U) == tagged(7U, 1U) && counted(tagged(7U, 3U), 7U) == tagged(7U, 4U),
              "barrier epoch: a cleared word starts at one, the launch's own count continues");
        check(counted(tagged(6U, 143U), 7U) == tagged(7U, 1U) && counted(tagged(6U, 144U), 7U) == tagged(7U, 1U) &&
                  counted(~0ULL, 7U) == tagged(7U, 1U),
              "barrier epoch: a partial or complete count of another launch is never counted");
        check(tagged(7U, 144U) != tagged(6U, 144U) && tagged(1U, 0U) != 0ULL, "barrier epoch: the tag is in the word");
        {
            const unsigned first = barrier_words::next_epoch(), second = barrier_words::next_epoch();
            check(first != 0U && second != 0U && first != second, "barrier epoch: fresh and never zero");
        }
        check(barrier_words::clearing_bytes(3U) == 48U, "barrier words: two 64-bit words per barrier");
        check(barrier_words::resident(12U, 3U, 4U) && !barrier_words::resident(13U, 3U, 4U) &&
                  !barrier_words::resident(0U, 3U, 4U), "barrier capacity: fit, one over and empty");
        int stream_a{}, stream_b{};
        check(!barrier_words::claim(nullptr, 0, &stream_a) && barrier_words::claim(barrier, 0, &stream_a) &&
                  barrier_words::claim(barrier, 0, &stream_a), "barrier owner: repeat on the owning stream");
        check(!barrier_words::claim(barrier, 1, &stream_a) && !barrier_words::claim(barrier, 0, &stream_b) &&
                  !barrier_words::claim(other, 0, &stream_a), "barrier owner: device, stream and words must match");
        barrier_words::release(other);
        check(!barrier_words::claim(other, 0, &stream_a), "barrier owner: only the owner releases");
        barrier_words::release(barrier);
        check(barrier_words::claim(other, 1, &stream_b), "barrier owner: free after release");
        barrier_words::release(other);
    }

    // Admission of the combine tail.
    namespace grouped = strix::moe_core::grouped_rows;
    constexpr unsigned top_k = 2U;
    static float down[rows * top_k * out], route[rows * top_k];
    static std::uint32_t combine_rows[rows * top_k];
    const grouped::CombineArgs combine{down, out, combine_rows, route, rows, top_k, out, output, out, nullptr};
    const grouped::CombineWindowTail moe{plan, lag, history, tape, sum, carry, false, true, true};
    check(grouped::combine_window_admits(combine, moe), "combine tail: admitted");
    auto one = combine;
    one.rows = 1U;
    auto pitched = combine;
    pitched.output_stride = out + 16U;
    auto aliased = moe;
    aliased.output = output;
    auto on_residual = moe;
    on_residual.residual = on_residual.output;
    auto on_down = moe;
    on_down.tape = down;
    check(!grouped::combine_window_admits(one, moe) && !grouped::combine_window_admits(pitched, moe) &&
              !grouped::combine_window_admits(combine, aliased) && grouped::combine_window_admits(combine, on_residual) &&
              !grouped::combine_window_admits(combine, on_down), "combine tail: rows, pitch, aliasing");
}

// Sites that remove whole launches of a window visit: the one-launch grouped plan and the q/k/v join.
void launches() {
    namespace cut = strix::exec::visit_cut;
    namespace plan = strix::moe_core::device_grouped;
    check(cut::moe_plan_launches(false) == 5U && cut::moe_plan_launches(true) == 1U &&
              plan::plan_launches(false) == 5U && plan::plan_launches(true) == 1U, "plan stage 5 -> 1");
    check(!cut::plan_rows(1) && cut::plan_rows(2) && cut::plan_rows(8) && !cut::plan_rows(9) &&
              cut::kPlanMaxRows == strix::moe_core::grouped_microscaled::kSparseDecodeRows, "plan rows 2..8");
    check(cut::qkv_launches(false, false, true) == 2U && cut::qkv_launches(false, true, false) == 3U &&
              cut::qkv_launches(false, false, false) == 3U && cut::qkv_launches(true, true, false) == 1U &&
              cut::qkv_launches(true, false, true) == 1U, "q/k/v projections 2 (local) / 3 (full) -> 1");
    check(!cut::join_rows(1) && cut::join_rows(2) && cut::join_rows(8) && !cut::join_rows(9), "join rows 2..8");
    check(cut::expert_stage_launches(false) == 4U && cut::expert_stage_launches(true) == 3U,
          "expert stage: the activation as the down tile's prologue, 4 -> 3");
    check(cut::controller_site_launches(false, 3U) == 9U && cut::controller_site_launches(true, 3U) == 5U &&
              cut::controller_site_launches(true, 1U) == 3U, "controller site: 3 x (readout, down, gate) -> 3 + 2");
    {
        // The down tile with the activation prologue: [gate | up] is one output row, the decode form holds the tile.
        namespace tiles = strix::moe_core::grouped_microscaled;
        static tiles::TileRows descriptors[2];
        static float gate_up[8], apart[8];
        tiles::Args down{descriptors, 2U, 1152U, 2304U, nullptr, nullptr, 8U};
        static std::uint16_t activation_rows[8];
        const tiles::ActivatedDown source{gate_up, apart, 4.0F, 6.0F, activation_rows, 2304U};
        const auto admits = [&](const tiles::Args& a, const tiles::ActivatedDown& p) {
            return tiles::activated_down_admits(a, p, 16U, 32U);
        };
        check(admits(down, source), "activation prologue: admitted");
        auto narrow = down;
        narrow.outputs = 2048U;
        auto tall = down;
        tall.max_tile_rows = 17U;
        auto unknown = down;
        unknown.max_tile_rows = 0U;
        auto rebased = down;
        static std::uint16_t image[8];
        rebased.rebase_to = image;
        check(!admits(narrow, source) && !admits(tall, source) && !admits(unknown, source) && !admits(rebased, source) &&
                  !admits(down, {gate_up, gate_up, 4.0F, 6.0F, activation_rows, 2304U}) &&
                  !admits(down, {gate_up, nullptr, 4.0F, 6.0F, activation_rows, 2304U}) &&
                  !admits(down, {gate_up, apart, 0.0F, 6.0F, activation_rows, 2304U}),
              "activation prologue: row shape, tile rows, a separate store, caps");
        // Review P2-3: the [gate | up] row comes from the descriptor's input, so its base and stride are required.
        check(!admits(down, {gate_up, apart, 4.0F, 6.0F, nullptr, 2304U}) &&
                  !admits(down, {gate_up, apart, 4.0F, 6.0F, activation_rows, 2303U}) &&
                  admits(down, {gate_up, apart, 4.0F, 6.0F, activation_rows, 4096U}),
              "activation prologue: the input image base and a [gate | up] stride that holds both halves");
    }

    // Admission of the one-launch plan: 128 experts, top-8, 4 rows (the C1 verify window).
    static unsigned ids[64], status[8], words[1024], count, failure;
    static float weights[64], fp32[64];
    static std::uint16_t bf16[64];
    static plan::ExpertWeights matrices[128];
    static plan::TileRows tiles[2][64];
    const auto args = [&](unsigned rows, unsigned top_k, unsigned experts, unsigned rows_per_tile) {
        return plan::Args{ids, weights, status, rows, top_k, experts, rows_per_tile, matrices,
                          {words, words + 200, words + 400, words + 500, words + 600, words + 700},
                          {fp32, words + 800, tiles[0], tiles[1], &count, &failure, 64U},
                          {bf16, fp32, 64U, 32U}};
    };
    check(plan::sparse_plan_admits(args(4U, 8U, 128U, 16U)) && plan::sparse_plan_admits(args(8U, 8U, 128U, 16U)) &&
              plan::sparse_plan_admits(args(2U, 8U, 128U, 64U)), "sparse plan: the verify window");
    check(!plan::sparse_plan_admits(args(9U, 4U, 128U, 16U)) && !plan::sparse_plan_admits(args(8U, 9U, 128U, 16U)) &&
              !plan::sparse_plan_admits(args(8U, 8U, 128U, 4U)) && !plan::sparse_plan_admits(args(4U, 8U, 48U, 16U)),
          "sparse plan: rows, assignments, one descriptor per expert, whole waves");
    auto histogram = args(4U, 8U, 128U, 16U);
    histogram.register_selected = &count;
    auto scatter = args(4U, 8U, 128U, 16U);
    scatter.out.publication = plan::Publication::scatter;
    auto imaged = args(4U, 8U, 128U, 16U);
    imaged.sparse_token_input = fp32;
    check(!plan::sparse_plan_admits(histogram) && !plan::sparse_plan_admits(scatter) &&
              !plan::sparse_plan_admits(imaged), "sparse plan: plain publication, no verdict, no token image");
}

// The sites added on top of the tails: admission of each form and the launches of a window visit.
void joined_sites() {
    namespace cut = visit_cut;
    namespace rows_core = strix::cuda_core;
    namespace block = strix::core::controller_block;
    namespace mix = strix::core::residual_mix;

    // q/k/v join routes (review P2-2): only the routes whose separate launches run the rows tile's text.
    check(cut::join_route_admitted(cut::JoinRoute::short_rows) && cut::join_route_admitted(cut::JoinRoute::planner_window) &&
              !cut::join_route_admitted(cut::JoinRoute::other), "join routes: short rows and the planner window only");

    // Expert stage forms: chosen by request or by both measured costs, never by default.
    check(!cut::form_chosen(cut::resolve_form(nullptr, nullptr, nullptr)) &&
              !cut::form_chosen(cut::resolve_form("", "3.0", nullptr)) &&
              !cut::form_chosen(cut::resolve_form(nullptr, nullptr, "2.0")), "expert form: unmeasured keeps the split chain");
    check(cut::form_chosen(cut::resolve_form(nullptr, "9.5", "7.25")) &&
              !cut::form_chosen(cut::resolve_form(nullptr, "7.25", "9.5")) &&
              !cut::form_chosen(cut::resolve_form(nullptr, "7.25", "7.25")), "expert form: the measured cheaper stage");
    check(cut::form_chosen(cut::resolve_form("1", "1.0", "9.0")) && !cut::form_chosen(cut::resolve_form("0", "9.0", "1.0")) &&
              !cut::form_chosen(cut::resolve_form("on", nullptr, nullptr)), "expert form: 1 / 0 are explicit");
    check(cut::expert_stage_launches(false) == 4U && cut::expert_stage_launches(true) == 3U &&
              cut::expert_stage_launches(false, true) == 3U && cut::expert_stage_launches(true, true) == 2U,
          "expert stage: 4, 3 with either prologue, 2 with both");
    // FAST lever: never the EXACT tier.
    check(!cut::route_fold_admitted(true, true) && cut::route_fold_admitted(true, false) &&
              !cut::route_fold_admitted(false, false), "route fold: by request, never EXACT");

    // Controllers: readout inside the down launch.
    check(cut::controller_site_launches(false, 3U) == 9U && cut::controller_site_launches(true, 3U) == 5U &&
              cut::controller_site_launches(true, 3U, true) == 2U && cut::controller_site_launches(true, 1U, true) == 2U &&
              cut::controller_site_launches(false, 1U, true) == 3U, "controllers: 9 -> 5 -> 2 per site, 3 -> 2 alone");
    {
        constexpr unsigned kRows = 4U, kWidth = rows_core::kControllerWidth;
        alignas(16) static float raw[kRows * kWidth], bank0[kRows * kWidth], bank1[kRows * kWidth], message[kRows * kWidth],
            output[kRows * kWidth], query[kWidth];
        alignas(16) static float scratch[2][kRows * (2U * kWidth + block::kRank + 1U) + 4U];
        alignas(16) static std::uint16_t down[block::kRank * 2U * kWidth], forget[kWidth * block::kRank],
            gain[kWidth * block::kRank], scale[kWidth];
        block::Args args{};
        args.raw = raw;
        args.bank0 = bank0;
        args.bank1 = bank1;
        args.query = query;
        args.down = down;
        args.forget = forget;
        args.gain = gain;
        args.scale = scale;
        args.output = output;
        args.rows = kRows;
        args.width = kWidth;
        args.rank = block::kRank;
        args.operand_epsilon = args.norm_epsilon = 1e-6F;
        args.round_operands = args.round_latent = true;
        args.scratch = scratch[0];
        args.scratch_elements = block::scratch_elements_for(kRows, kWidth);
        check(rows_core::controller_block_banks_form(args) && rows_core::controller_block_banks_admits(args) &&
                  rows_core::controller_block_narrow_admits(args) && !rows_core::controller_block_admits(args),
              "controller banks form: admitted, and not the message form");
        auto given = args;
        given.bank0 = given.bank1 = nullptr;
        given.message = message;
        check(!rows_core::controller_block_banks_form(given) && rows_core::controller_block_admits(given) &&
                  rows_core::controller_block_narrow_admits(given) && !rows_core::controller_block_banks_admits(given),
              "controller message form: unchanged");
        auto no_query = args;
        no_query.query = nullptr;
        auto one_bank = args;
        one_bank.bank1 = nullptr;
        auto both = args;
        both.message = message;
        auto short_scratch = args;
        short_scratch.scratch_elements -= 1U;
        auto bank_in_scratch = args;
        bank_in_scratch.bank1 = scratch[0];
        auto tall = args;
        tall.rows = block::kMaxRows + 1U;
        check(!rows_core::controller_block_banks_admits(no_query) && !rows_core::controller_block_banks_admits(one_bank) &&
                  !rows_core::controller_block_narrow_admits(both) && !rows_core::controller_block_banks_admits(short_scratch) &&
                  !rows_core::controller_block_banks_admits(bank_in_scratch) && !rows_core::controller_block_banks_admits(tall),
              "controller banks form: query, both banks, one form, the readout plane, aliasing, rows");
        // One form per site launch.
        alignas(16) static float output2[kRows * kWidth];
        block::Streams site{};
        site.count = 2U;
        site.args[0] = args;
        site.args[1] = args;
        site.args[1].output = output2;
        site.args[1].scratch = scratch[1];
        check(rows_core::controller_block_site_banks_admits(site) && rows_core::controller_block_site_narrow_admits(site) &&
                  !rows_core::controller_block_site_admits(site), "controller banks site: two streams");
        site.args[1] = given;
        site.args[1].output = output2;
        site.args[1].scratch = scratch[1];
        check(!rows_core::controller_block_site_narrow_admits(site), "controller site: one form per launch");
    }

    // norm_join and read_norm_join.
    {
        constexpr unsigned kRows = 4U, kIn = 2304U, kOut = 64U;
        alignas(16) static float raw[2][kRows * kIn], normalized[2][kRows * kIn], y[3][kRows * kOut], other[kRows * kIn];
        alignas(16) static std::uint16_t w[3][kOut * kIn], gain[2][kIn];
        rows_core::MmaGroupTable table{};
        for (unsigned j = 0; j < 3U; ++j) {
            table.jobs[j] = {w[j], normalized[j == 2U ? 1U : 0U], y[j], nullptr, kOut, kIn, j == 1U};
            table.tiles.add(kOut / strix::core::rows::kTileOut);
        }
        rows_core::Bf16JoinSite site{};
        site.count = 2U;
        site.epsilon = 1e-6F;
        site.norms[0] = {raw[0], normalized[0], gain[0]};
        site.norms[1] = {raw[1], normalized[1], nullptr};
        check(rows_core::bf16_norm_join_admits(table, kRows, site), "norm join: admitted (a unit-gain norm included)");
        check(!rows_core::bf16_norm_join_admits(table, 9U, site) && !rows_core::bf16_norm_join_admits(table, 0U, site),
              "norm join: 1..8 rows");
        const auto with = [&](auto&& change) {
            auto t = table;
            auto s = site;
            change(t, s);
            return rows_core::bf16_norm_join_admits(t, kRows, s);
        };
        using Table = rows_core::MmaGroupTable;
        using Site = rows_core::Bf16JoinSite;
        check(!with([](Table& t, Site&) { t.jobs[1].x = other; }), "norm join: every job reads a bound norm");
        check(!with([](Table&, Site& s) { s.count = 1U; }), "norm join: a job of an unbound norm declines");
        check(!with([](Table& t, Site&) { t.jobs[2].x = normalized[0]; }), "norm join: every norm feeds a tile");
        check(!with([](Table&, Site& s) { s.epsilon = 0.0F; }) && !with([](Table&, Site& s) { s.norms[0].raw = nullptr; }) &&
                  !with([](Table&, Site& s) { s.norms[0].raw = raw[0] + 1; }) &&
                  !with([](Table&, Site& s) { s.norms[0].gain = gain[0] + 1; }),
              "norm join: epsilon, raw rows, 16-byte loads");
        check(!with([](Table&, Site& s) { s.norms[0].raw = normalized[0]; }) &&
                  !with([](Table&, Site& s) { s.norms[1].raw = normalized[0]; }) &&
                  !with([](Table& t, Site&) { t.jobs[0].y = raw[0]; }) &&
                  !with([](Table& t, Site&) { t.jobs[0].y = normalized[1]; }) &&
                  !with([](Table& t, Site&) { t.jobs[1].y = y[0]; }),
              "norm join: nothing stored shares a byte with a row another CTA reads, stores apart");
        check(!with([](Table& t, Site&) { t.jobs[0].in = 2305U; }) && !with([](Table& t, Site&) { t.jobs[0].out = 60U; }),
              "norm join: whole K32 blocks and sixteen-output tiles");
        // The persistent form binds the row-grid read + norm of the same rows.
        alignas(16) static float bank[kRows * kIn], current[kRows * kIn], queries[kIn], readout[kRows * kIn];
        static unsigned long long barrier[2];
        mix::TransitionArgs transition{};
        const std::array<mix::ConstRows, 1> previous{mix::ConstRows(bank)};
        const std::array<mix::MutableRows, 1> raws{mix::MutableRows(readout)}, norms{mix::MutableRows(normalized[0])};
        const std::array<const std::uint16_t*, 1> gains{gain[0]};
        const bool bound = mix::bind_residual_read_norm(transition, previous, mix::ConstRows(current),
                                                        mix::ConstRows(queries), raws, norms, gains, kIn, 1e-6F, 1e-6F, kRows);
        check(bound, "read norm join: binds");
        rows_core::MmaGroupTable one{};
        one.jobs[0] = {w[0], normalized[0], y[0], nullptr, kOut, kIn, false};
        one.tiles.add(kOut / strix::core::rows::kTileOut);
        rows_core::Bf16JoinSite phase{};
        phase.read_norm = &transition;
        check(!rows_core::bf16_read_norm_join_admits(one, kRows, phase), "read norm join: needs barrier words");
        phase.barrier = barrier;
        check(rows_core::bf16_read_norm_join_admits(one, kRows, phase), "read norm join: admitted");
        check(!rows_core::bf16_read_norm_join_admits(one, kRows - 1U, phase), "read norm join: the transition's rows");
        check(!rows_core::bf16_norm_join_admits(one, kRows, phase), "join forms: one per launch");
        rows_core::MmaGroupTable narrow{};
        narrow.jobs[0] = {w[0], normalized[0], y[0], nullptr, 32U, kIn, false};
        narrow.tiles.add(2U);
        check(!rows_core::bf16_read_norm_join_admits(narrow, kRows, phase), "read norm join: a CTA per row");
        check(rows_core::join_site_launches(false) == 2U && rows_core::join_site_launches(true) == 1U &&
                  cut::join_input_launches(false) == 2U && cut::join_input_launches(true) == 1U, "join input 2 -> 1");
    }

    // Gather as the gate-up tile's prologue.
    {
        namespace tiles = strix::moe_core::grouped_microscaled;
        static tiles::TileRows descriptors[2];
        static float tokens[8];
        static std::uint32_t map[8];
        static std::uint16_t image[8];
        tiles::Args gate_up{descriptors, 2U, 2304U, 2304U, nullptr, nullptr, 8U};
        const tiles::GatheredGateUp source{tokens, 2304U, map, image};
        const auto admits = [&](const tiles::Args& a, const tiles::GatheredGateUp& s) {
            return tiles::gathered_gate_up_admits(a, s, 16U, 32U);
        };
        check(admits(gate_up, source), "gathered gate-up: admitted");
        auto tall = gate_up;
        tall.max_tile_rows = 17U;
        auto unknown = gate_up;
        unknown.max_tile_rows = 0U;
        auto rebased = gate_up;
        rebased.rebase_to = image;
        auto fp16 = gate_up;
        fp16.arithmetic = tiles::Arithmetic::pretile_fp16;
        check(!admits(tall, source) && !admits(unknown, source) && !admits(rebased, source) && !admits(fp16, source) &&
                  !admits(gate_up, {nullptr, 2304U, map, image}) && !admits(gate_up, {tokens, 2303U, map, image}) &&
                  !admits(gate_up, {tokens, 2304U, nullptr, image}) && !admits(gate_up, {tokens, 2304U, map, nullptr}),
              "gathered gate-up: tile rows, plain BF16 arithmetic, token rows, the map, the image base");
    }

    // Launches of the site-governed segments of one window visit (code paths; the rest of a visit does not change).
    using cut::TailLevel;
    const cut::WindowVisit local{};  // pass 0, local attention, add visit, taped
    cut::WindowSites sites{};
    check(cut::window_visit_launches(local, sites) == 2U + 2U + 7U + 2U + 5U + 4U + 5U, "window visit: the split chain, 27");
    sites.level = TailLevel::tail;
    sites.read_norm = true;
    check(cut::window_visit_launches(local, sites) == 1U + 2U + 1U + 1U + 5U + 4U + 1U, "window visit: tails + read_norm, 15");
    sites.qkv_join = sites.moe_plan = sites.controller_site = true;
    sites.expert_prologue = true;
    check(cut::window_visit_launches(local, sites) == 9U, "window visit: plan, join and expert prologue, 9");
    sites.gather_gate_up = sites.controller_read = sites.norm_join = true;
    check(cut::window_visit_launches(local, sites) == 8U, "window visit: the gathered gate-up, 8");
    sites.persistent = true;
    check(cut::window_visit_launches(local, sites) == 6U, "window visit: both persistent kernels, 6");
    sites.expert_prologue = sites.gather_gate_up = false;  // forms not chosen by their measurement
    check(cut::window_visit_launches(local, sites) == 8U, "window visit: persistent, split expert stage, 8");
    // Physical layer 0 (no readout): the norm joins the projections' launch.
    cut::WindowVisit first = local;
    first.first_layer = true;
    cut::WindowSites before{TailLevel::tail, true, true, true, true, false, true, false, false, false};
    cut::WindowSites after = before;
    after.norm_join = true;
    check(cut::window_visit_launches(first, before) - cut::window_visit_launches(first, after) == 1U,
          "first layer: the input norm leaves, one launch per step");
    // A pass 1-2 visit: three attention controllers and the MoE controller.
    cut::WindowVisit later = local;
    later.pass0 = false;
    later.full = true;
    cut::WindowSites y{TailLevel::tail, true, true, true, true, false, true, false, false, false};
    cut::WindowSites z = y;
    z.controller_read = true;
    check(cut::window_visit_launches(later, y) == 5U + 1U + 1U + 3U + 1U + 3U + 1U &&
              cut::window_visit_launches(later, z) == 2U + 1U + 1U + 2U + 1U + 3U + 1U,
          "pass 1-2 visit: controllers 5 + 3 -> 2 + 2");
}

}  // namespace

int main() {
    switches();
    recipe();
    window();
    tails();
    launches();
    joined_sites();
    std::printf("visit cut backend: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
