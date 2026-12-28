#include "strix/exec/verify_program.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"
#include "strix/spec/verify/linear_verify_step.hpp"
#include "strix/graph/model_decl.hpp"

#include "executor_cpu_binding.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <utility>

namespace {

namespace ex = strix::exec;
namespace gr = strix::graph;
namespace se = strix::session;
namespace sp = strix::spec;
namespace st = strix::state;

void check(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

template <class Error, class Call>
void rejects(Call call, const char* message) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

constexpr std::uint32_t noise = 700;
constexpr std::uint32_t slot = 3;
constexpr std::uint32_t initial_anchor = 11;
constexpr se::RingPlan geometry(4, 3, 8);

struct Image {
    std::array<float, 4> logits;
    std::uint32_t input;
    std::uint32_t carry;
};

struct Row {
    Image state;
    ex::RowOut pick;
};

struct Trace {
    std::map<ex::ProgramKey, unsigned> compiles;
    std::map<ex::ProgramKey, unsigned> verifies;
    unsigned drafts = 0;
    unsigned draft_catchups = 0;
    float confidence = 0.95F;
    std::optional<std::uint32_t> correction;
    std::optional<std::uint32_t> stop;
    bool fail_catchup = false;
};

Row serial_row(std::uint32_t token, std::uint32_t position, std::uint32_t previous, const Trace& trace) {
    const auto carry = std::rotl(previous, 5) ^ (token + position);
    const auto score = static_cast<float>(carry & 0xffU) * 0.125F;
    const auto pick = trace.correction == position ? token + 50U : token + 1U;
    const auto status = trace.stop == position ? ex::RowStatus::stop : ex::RowStatus::picked;
    return {{{score, score - 0.5F, -score, -0.0F}, token, carry}, {pick, score, score - 0.5F, status}};
}

using Runner = se::DraftVerifyRunner<Image, std::uint32_t>;
using Ring = Runner::Ring;

struct ScriptArgs {
    Trace* trace;
    const Ring* ring;
    ex::BufferId output;
    ex::ProgramKey key;
};

void script(std::span<const std::byte> raw, const ex::Grid&, const ex::CpuLaunchContext& ctx) {
    ScriptArgs args{};
    check(raw.size() == sizeof(args), "script args size");
    std::memcpy(&args, raw.data(), sizeof(args));
    auto& trace = *args.trace;
    const auto& desc = ctx.step;
    if (args.key.graph_id != 0) {
        if (args.key.phase == ex::Phase::draft) {
            ++trace.drafts;
            check(desc.h.rows == 8 && desc.row[7].token == noise, "P1 block input layout");
            for (std::uint32_t i = 1; i < desc.h.rows; ++i) {
                auto output = ctx.arena_row(args.output, i);
                std::memcpy(output.data(), &trace.confidence, sizeof(trace.confidence));
                ctx.picks[i] = {desc.row[0].token + i, 0.0F, 0.0F, ex::RowStatus::picked};
            }
        } else {
            check(args.key.phase == ex::Phase::state_only, "unexpected draft program phase");
            ++trace.draft_catchups;
            if (trace.fail_catchup) throw std::runtime_error("injected P1 catch-up failure");
            const auto token = desc.row[0].token;
            std::memcpy(ctx.arena_row(args.output, 0).data(), &token, sizeof(token));
        }
        return;
    }

    ++trace.verifies[args.key];
    const auto frontier = args.ring->committed();
    auto carry = frontier == 0 ? 0U : args.ring->convolution_at(frontier - 1U);
    for (std::uint32_t i = 0; i < desc.h.rows; ++i) {
        if (!ex::step_row_valid(desc, i)) continue;
        const auto& row = desc.row[i];
        check(row.slot == slot && row.position == frontier + i &&
              row.ancestors == (1U << i) - 1U && row.parent == (i ? i - 1U : ex::kStepNoParent) &&
              row.flags == (ex::step_valid | ex::step_pending_state), "X3 verify row topology");
        const auto output = serial_row(row.token, row.position, carry, trace);
        ctx.picks[i] = output.pick;
        std::memcpy(ctx.arena_row(args.output, i).data(), &output.state, sizeof(Image));
        carry = output.state.carry;
    }
}

constexpr gr::StageDecl stages[] = {
    {.id = "script", .op = gr::Op::argmax, .entry = "script", .in = {"token"}, .out = "row"},
};

sp::ChanceWindowTables tables() {
    sp::ChanceWindowTables costs;
    costs.calibration = {{0.0F, 0.0}, {0.5F, 1.0}};
    costs.verify_ms.resize(8);
    for (std::size_t i = 0; i < costs.verify_ms.size(); ++i)
        costs.verify_ms[i].fill(1.0 + static_cast<double>(i) / 10.0);
    costs.verify_ms[7].fill(1.4);
    return costs;
}

st::Layout draft_layout() {
    constexpr st::Decl decls[] = {{.id = "draft", .kind = st::Kind::draft,
                                  .dtype = st::Dtype::u32, .dims = {1}}};
    return st::layout(decls, gr::ModelDecl{}, 32, 1, {.max_pending = 8});
}

struct Fixture {
    Trace trace;
    std::array<Image, geometry.window_cells()> window{};
    std::array<std::uint32_t, geometry.convolution_cells()> convolution{};
    Ring ring{geometry, window, convolution};
    alignas(256) std::array<std::byte, 4096> arena{};
    ex::CpuExecutor executor{arena};
    gr::StageGraph graph{.before = stages};
    ex::Compiler compiler{
        graph, [](const ex::ProgramKey&, const gr::Instance&) {
            return ex::BufferLayout{ex::BufferStorage::arena, sizeof(Image), 0};
        },
        [this](const ex::LaunchBindingRequest& request) {
            ++trace.compiles[request.key];
            const ScriptArgs args{&trace, &ring, request.launch.stages.front().output, request.key};
            const auto raw = std::as_bytes(std::span(&args, 1));
            ex::KernelBinding binding;
            binding.identity = binding.exact_identity = "b1-test-script/v1";
            binding.grid_by_context = request.key.graph_id == 0;
            binding.args.assign(raw.begin(), raw.end());
            return ex::bind_cpu_reference(std::move(binding), script);
        }, {}, [](const gr::StageGraph& decl, const ex::ProgramKey& key) {
            return gr::launch_plan(decl, 0, key.rows, {});
        }
    };
    std::optional<st::CpuState> state;
    std::vector<Image> serial;
    std::uint32_t anchor = initial_anchor;
    bool unmask_padding = false;

    explicit Fixture(bool stateful = false) {
        if (stateful) state.emplace(draft_layout());
    }

    std::span<const std::byte> image(const ex::Program& program, std::uint32_t row) const {
        const auto& buffer = program.buffers[program.launches.front().stages.front().output];
        const auto offset = buffer.arena_offset + row * buffer.layout.row_stride;
        return std::span(arena).subspan(static_cast<std::size_t>(offset), sizeof(Image));
    }

    static constexpr sp::DraftDecl declaration{
        .id = "block", .kind = sp::DraftKind::block, .graph = "draft.block", .block = 8,
        .noise_token = noise, .attention = sp::DraftAttention::block_noncausal, .confidence = "p"
    };

    ex::DraftRunner drafter(bool device = false) {
        if (device) {
            return ex::DraftRunner(declaration, ex::DraftRunner::DeviceBinding{
                .key = {.graph_id = 1},
                .submit = [this](const ex::ProgramKey& key, const ex::StepBlock& step,
                                 std::span<ex::RowOut> picks, std::span<float> confidence) {
                    check(key.phase == ex::Phase::draft && key.rows == step.h.rows, "device draft key");
                    const auto rows = std::span(step.row).first(step.h.rows);
                    const auto& program = compiler.get(key);
                    executor.wait(executor.submit(program, {rows}), picks);
                    check(std::memcmp(executor.descriptor(), &step, sizeof(step)) == 0, "device draft descriptor");
                    for (std::uint32_t i = 0; i < confidence.size(); ++i) {
                        if (rows[i].flags & ex::step_sample)
                            std::memcpy(&confidence[i], image(program, i).data(), sizeof(float));
                    }
                }
            });
        }

        ex::DraftRunner::CpuBinding binding{compiler, executor, arena, {.graph_id = 1}};
        binding.confidence = [this](const ex::Program& program, std::span<const std::byte>, std::uint32_t row) {
            float confidence = 0.0F;
            std::memcpy(&confidence, image(program, row).data(), sizeof(confidence));
            return confidence;
        };
        if (state) {
            binding.state = &*state;
            binding.state_rows = [this](const ex::Program& program, st::Row, std::uint32_t row,
                                        std::span<st::Row> out) {
                out[0] = image(program, row).first(sizeof(std::uint32_t));
            };
        }
        return ex::DraftRunner(declaration, std::move(binding));
    }

    Runner runner(ex::DraftRunner& draft) {
        return Runner(ring, anchor, slot, draft, compiler, tables(),
            [this](const ex::Program& program, const ex::StepBlock& desc, const Ring&,
                   std::span<ex::RowOut> picks, std::span<Image> rows, std::span<std::uint32_t> carry) {
                executor.wait(executor.submit(program, {std::span(desc.row).first(desc.h.rows)}), picks);
                check(std::memcmp(executor.descriptor(), &desc, sizeof(desc)) == 0, "CPU did not receive the X3 block");
                for (std::uint32_t i = 0; i < rows.size(); ++i) {
                    std::memcpy(&rows[i], image(program, i).data(), sizeof(Image));
                    carry[i] = rows[i].carry;
                }
                if (unmask_padding) picks.back().status = ex::RowStatus::picked;
            });
    }

    Row next() {
        const auto previous = serial.empty() ? 0 : serial.back().carry;
        const auto row = serial_row(anchor, static_cast<std::uint32_t>(serial.size()), previous, trace);
        serial.push_back(row.state);
        anchor = row.pick.id;
        return row;
    }

    void prime(std::size_t rows) {
        for (std::size_t i = 0; i < rows; ++i) {
            const auto row = next();
            ring.stage({&row.state, 1}, {&row.state.carry, 1});
            ring.commit_staged(1);
        }
    }

    void compare_state() const {
        check(ring.committed() == serial.size() && ring.staged_rows() == 0, "published target frontier");
        const auto keep = std::min(serial.size(), geometry.window());
        for (auto pos = serial.size() - keep; pos < serial.size(); ++pos)
            check(std::memcmp(&serial[pos], &ring.window_at(pos), sizeof(Image)) == 0, "target window bytes");
        const auto taps = std::min(serial.size(), geometry.taps());
        for (auto pos = serial.size() - taps; pos < serial.size(); ++pos)
            check(serial[pos].carry == ring.convolution_at(pos), "target convolution bytes");
        rejects<std::out_of_range>([this] { (void)ring.window_at(serial.size()); },
                                   "uncommitted row was visible");
    }

    void compare(const se::DraftVerifyStep& step, std::uint32_t width, std::uint32_t drafts, std::uint32_t kept) {
        check(step.decision.rows == width && step.decision.k == drafts && step.kept == kept,
              "unexpected ChanceWindow shape or acceptance");
        check(step.decision.padded == (width > drafts + 1U), "unexpected ChanceWindow padding");
        check(step.decision.source == (drafts == 0U ? sp::Source::serial : sp::Source::model), "wrong proposal source");
        for (const auto& pick : step.committed_picks()) {
            const auto expected = next().pick;
            check(pick.id == expected.id && pick.status == expected.status &&
                  std::bit_cast<std::uint32_t>(pick.top1) == std::bit_cast<std::uint32_t>(expected.top1) &&
                  std::bit_cast<std::uint32_t>(pick.top2) == std::bit_cast<std::uint32_t>(expected.top2),
                  "target pick or score differs from serial");
        }
        compare_state();
    }
};

void plan_test() {
    Fixture fixture;
    fixture.prime(2047);
    auto draft = fixture.drafter();
    auto runner = fixture.runner(draft);
    const auto& plan = runner.plan();
    check(std::ranges::equal(plan.widths(), std::array{1U, 2U, 4U, 8U}), "unexpected B1 widths");
    check(plan.keys().size() == 4 * sp::context_bins, "wrong B1 warm set");
    constexpr std::array<std::uint64_t, 5> boundaries{0, 2048, 8192, 32768, 131072};
    for (const auto width : plan.widths()) {
        for (std::size_t i = 0; i < boundaries.size(); ++i) {
            const auto& key = plan.key(width, boundaries[i]);
            check(key.ctx_bucket == i + 1 && key.rows == width && key.phase == ex::Phase::verify &&
                  key.graph_id == 0 && !key.sampled && !key.tree, "invalid bucket key");
            if (i != 0) check(plan.key(width, boundaries[i] - 1).ctx_bucket == i, "bucket changed early");
        }
    }
    fixture.compiler.warm(plan.keys());
    fixture.compare(runner.step(8, 2), 2, 1, 2);
    fixture.compare(runner.step(8, 2), 2, 1, 2);
    fixture.compare(runner.step(8, 2), 2, 1, 2);
    check(fixture.trace.verifies.at(plan.key(2, 2047)) == 1 &&
          fixture.trace.verifies.at(plan.key(2, 2048)) == 2, "verify dispatch did not follow the frontier bucket");
    for (const auto& key : plan.keys()) check(fixture.trace.compiles.at(key) == 1, "verify key was recompiled");

    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    check(plan.row_limit(max - 1, 8) == 1 && plan.row_limit(max, 8) == 0 &&
          plan.row_limit(0, 7) == 4, "X3 frontier or width clamp");
    check(plan.describe(1, max - 1, slot, initial_anchor, {}).row[0].position == max - 1, "last X3 position");
    rejects<std::invalid_argument>([&] { (void)plan.describe(2, max - 1, slot, initial_anchor, {}); },
                                   "X3 frontier overflow was accepted");
    const se::VerifyWindowPlan narrow(se::RingPlan(4, 3, 3));
    check(std::ranges::equal(narrow.widths(), std::array{1U, 2U}), "ring capacity did not restrict widths");
    const se::VerifyWindowPlan moe(se::RingPlan(4, 3, 8), {}, ex::VerifyFamily::moe);
    check(std::ranges::equal(moe.widths(), std::array{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U}), "MoE widths");
    constexpr std::array<unsigned, 6> proposed{1, 2, 3, 4, 5, 6};
    const auto exact = moe.describe(7, max - 7, slot, initial_anchor, proposed);
    check(moe.row_limit(max - 7, 8) == 7 && exact.h.rows == 7 && exact.h.valid_mask == 127,
          "MoE should fit seven real rows at the position cap");
    std::puts("PASS B1 X3 verify keys and padding");
}

// The incumbent draft-verify descriptor, kept here verbatim as the byte reference of the shared builder.
ex::StepBlock incumbent_describe(std::uint32_t width, std::uint64_t frontier, std::uint32_t lane,
                                 std::uint32_t anchor, std::span<const std::uint32_t> drafts) {
    const auto valid = static_cast<std::uint32_t>(drafts.size()) + 1U;
    ex::StepBlock step{};
    step.h.rows = width;
    step.h.valid_mask = (1U << valid) - 1U;
    for (std::uint32_t i = 0; i < valid; ++i) {
        step.row[i] = {i ? drafts[i - 1U] : anchor, static_cast<std::uint32_t>(frontier) + i, lane,
                       i ? i - 1U : ex::kStepNoParent, (1U << i) - 1U,
                       ex::step_valid | ex::step_pending_state, 0, 0};
    }
    return step;
}

void linear_descriptor_test() {
    const se::VerifyWindowPlan plan(se::RingPlan(4, 3, 8));
    check(std::ranges::equal(plan.widths(), std::array{1U, 2U, 4U, 8U}), "descriptor plan widths");
    constexpr std::array<std::uint32_t, 7> drafts{101U, 7U, 65535U, 3U, 0U, 99U, 12U};
    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    std::size_t cases = 0;
    for (const auto width : plan.widths()) {
        for (std::uint32_t count = 0; count < width; ++count) {
            for (const std::uint64_t frontier : {std::uint64_t{0}, std::uint64_t{100}, std::uint64_t{2047},
                                                 std::uint64_t{max} - width}) {
                for (const std::uint32_t lane : {0U, 5U}) {
                    const auto used = std::span(drafts).first(count);
                    const auto shared = plan.describe(width, frontier, lane, 42U, used);
                    const auto reference = incumbent_describe(width, frontier, lane, 42U, used);
                    check(std::memcmp(&shared, &reference, sizeof(shared)) == 0,
                          "draft verify descriptor bytes changed");
                    ++cases;
                }
            }
        }
    }

    // Forced rows: three ids at position 100 in a width-four program. Row 1 sees row 0 and itself (the
    // CUDA pending-row K/V lookup matches inclusive ancestors only); the draft-verify window shows row 0.
    constexpr std::array<std::uint32_t, 3> forced{11U, 17U, 23U};
    const auto bucket = ex::verify_bucket(static_cast<std::uint32_t>(forced.size()));
    const auto key = ex::verify_program_key({.ctx_bucket = 2U}, bucket);
    check(key.phase == ex::Phase::verify && key.rows == 4U && key.ctx_bucket == 2U &&
          ex::verify_bucket(4U) == bucket && ex::verify_bucket(5U) == 8U, "wrong T bucket key");
    const auto inclusive = ex::verify_program_step(key, forced, 100U, 0U, se::LinearVerifyRows::inclusive_valid, 100U);
    const auto original = se::linear_verify_step({4U, 100U, 0U, 100U, se::LinearVerifyRows::inclusive_valid}, forced);
    check(std::memcmp(&inclusive, &original, sizeof(inclusive)) == 0, "forced descriptor bytes changed");
    const auto exclusive = se::linear_verify_step({4U, 100U, 0U, 0U, se::LinearVerifyRows::exclusive_pending}, forced);
    check(inclusive.h.rows == 4U && inclusive.h.valid_mask == 7U && inclusive.h.step == 100U &&
          inclusive.h.feed_mask == 0U, "forced descriptor header");
    for (std::uint32_t row = 0; row < forced.size(); ++row) {
        const auto& in = inclusive.row[row];
        const auto& ex_row = exclusive.row[row];
        check(in.token == forced[row] && in.position == 100U + row && in.slot == 0U &&
              in.parent == (row == 0U ? ex::kStepNoParent : row - 1U) && in.flags == ex::step_valid &&
              in.ancestors == (2U << row) - 1U, "inclusive forced row");
        check(ex_row.parent == in.parent && ex_row.ancestors == (1U << row) - 1U &&
              ex_row.flags == (ex::step_valid | ex::step_pending_state), "exclusive forced row");
    }
    check(inclusive.row[1].ancestors == 0b11U && exclusive.row[1].ancestors == 0b01U, "row 1 visibility");
    const ex::StepRow zero{};
    check(std::memcmp(&inclusive.row[3], &zero, sizeof(zero)) == 0 && !ex::step_row_valid(inclusive, 3U),
          "padding row must stay masked and zero");

    rejects<std::invalid_argument>([&] {
        (void)se::linear_verify_step({2U, 0U, 0U, 0U, se::LinearVerifyRows::inclusive_valid}, forced);
    }, "linear window wider than its program was accepted");
    rejects<std::invalid_argument>([&] {
        (void)se::linear_verify_step({4U, 0U, 0U, 0U, se::LinearVerifyRows::inclusive_valid}, {});
    }, "empty linear window was accepted");
    rejects<std::invalid_argument>([&] {
        (void)se::linear_verify_step({4U, max - 1U, 0U, 0U, se::LinearVerifyRows::inclusive_valid}, forced);
    }, "linear window past the last position was accepted");
    std::printf("PASS B1 linear verify descriptor: %zu draft-verify windows byte-identical, forced rows inclusive\n",
                cases);
}

void greedy_test(bool device) {
    Fixture fixture;
    auto draft = fixture.drafter(device);
    auto runner = fixture.runner(draft);
    check(runner.step(0).kept == 0 && runner.step(8, 0).kept == 0 && fixture.trace.drafts == 0,
          "zero budget executed a pass");
    fixture.trace.correction = 0;
    fixture.compare(runner.step(8), 8, 7, 1);
    const auto rejected = serial_row(initial_anchor + 1U, 1U, fixture.serial.front().carry, fixture.trace).state;
    const auto& rejected_cell = fixture.window[geometry.window_cell(1U)];
    check(std::memcmp(&rejected, &rejected_cell, sizeof(rejected)) == 0 &&
          fixture.convolution[geometry.convolution_cell(1U)] == rejected.carry,
          "reject restored staged bytes instead of hiding them behind the frontier");
    fixture.trace.correction = 2;
    fixture.compare(runner.step(8), 8, 7, 2);
    fixture.compare(runner.step(8), 8, 7, 8);
    check(fixture.trace.verifies.at(runner.plan().key(8, 0)) == 3, "target replayed after partial acceptance");

    fixture.unmask_padding = true;
    rejects<std::runtime_error>([&] { (void)runner.step(5); }, "unmasked padding was accepted");
    fixture.compare_state();
    fixture.unmask_padding = false;
    const auto first_padding = fixture.ring.committed() + 5U;
    const auto window_before = fixture.window;
    const auto convolution_before = fixture.convolution;
    fixture.compare(runner.step(5), 8, 4, 5);
    for (auto pos = first_padding; pos < first_padding + 3U; ++pos) {
        const auto wi = geometry.window_cell(pos);
        const auto ci = geometry.convolution_cell(pos);
        check(std::memcmp(&fixture.window[wi], &window_before[wi], sizeof(Image)) == 0 &&
              fixture.convolution[ci] == convolution_before[ci], "padding wrote a ring cell");
    }
    fixture.trace.confidence = 0.1F;
    fixture.compare(runner.step(8), 1, 0, 1);
    const auto prior_drafts = fixture.trace.drafts;
    fixture.compare(runner.step(1), 1, 0, 1);
    check(fixture.trace.drafts == prior_drafts, "one remaining token still drafted");
    fixture.trace.confidence = 0.95F;
    fixture.compare(runner.step(8, 3), 2, 1, 2);
    fixture.trace.stop = static_cast<std::uint32_t>(fixture.serial.size()) + 1U;
    const auto stop = runner.step(8, 4);
    fixture.compare(stop, 4, 3, 2);
    check(stop.stopped && runner.step(8).kept == 0, "matching stop did not end the stream");
    check(fixture.trace.draft_catchups == 0U, "stateless draft launched a restore or catch-up");
    std::puts(device ? "PASS B1 device binding on CPU executor: greedy picks and ring bytes match serial without restore"
                     : "PASS B1 greedy picks, logits and ring bytes match serial");
}

// The incumbent block forward used ParallelBlockDrafter's full-width
// request and returned selector picks from rows 1..k.
class LegacyForward final : public sp::BlockForward {
public:
    void forward(const sp::BlockRequest& request, std::vector<std::uint32_t>& proposals,
                 std::vector<float>& confidence) override {
        check(request.ids.size() == 8U && request.prefix == 0U && request.ids.back() == noise, "legacy DFlash layout");
        for (std::uint32_t i = 1U; i <= request.k; ++i) proposals.push_back(request.ids.front() + i);
        confidence.assign(request.k, 0.95F);
    }
    void accept(std::span<const std::uint32_t>) override {}
};

void proposal_parity() {
    Fixture fixture;
    auto draft = fixture.drafter(true);
    LegacyForward forward;
    sp::BlockPolicy policy{.block = 8U, .fill_token = noise, .ring = 8U, .draft_layers = 1U};
    sp::ParallelBlockDrafter legacy(policy, forward);
    legacy.start(initial_anchor, 11U);
    draft.start(initial_anchor, 11U);
    std::vector<std::uint32_t> expected, actual;
    legacy.draft({}, 7U, expected);
    draft.draft({}, 7U, actual);
    check(expected == actual, "device proposals differ from incumbent");
    constexpr std::array emitted{initial_anchor + 1U, 70U};
    legacy.accept(emitted);
    draft.accept(emitted);
    check(fixture.trace.drafts == 1U && fixture.trace.draft_catchups == 0U, "reject reran the draft");
    legacy.draft({}, 2U, expected);
    draft.draft({}, 2U, actual);
    check(expected == actual && actual == std::vector<std::uint32_t>{71U, 72U}, "device draft used a rejected anchor");
    check(fixture.trace.compiles.at({.phase = ex::Phase::draft, .rows = 8U, .graph_id = 1U}) == 1U,
          "new anchor or proposal count compiled another draft program");
    std::puts("PASS B1 device proposals match the incumbent across partial reject");
}

void retry_test() {
    Fixture fixture(true);
    auto draft = fixture.drafter();
    auto runner = fixture.runner(draft);
    fixture.compare(runner.step(8), 8, 7, 8);
    fixture.trace.fail_catchup = true;
    rejects<std::runtime_error>([&] { (void)runner.step(8); }, "P1 catch-up failure was ignored");
    fixture.compare_state();
    const auto& lane = fixture.state->entry(0, 0);
    check(lane.frontier == 8 && lane.pending == 0, "P1 changed its published frontier on failure");
    fixture.trace.fail_catchup = false;
    fixture.compare(runner.step(8), 8, 7, 8);
    check(lane.frontier == 16 && lane.pending == 0, "P1 frontier did not advance on retry");
    for (std::uint32_t i = 0; i < lane.frontier; ++i) {
        const auto bytes = fixture.state->committed_row(0, 0, i);
        check(bytes.size() == sizeof(std::uint32_t) &&
              std::memcmp(bytes.data(), &fixture.serial[i].input, bytes.size()) == 0, "P1 committed wrong input");
    }
    std::puts("PASS B1 failed catch-up leaves both frontiers ready to retry");
}

void resident_history_test() {
    constexpr unsigned channels = 3U, history = 4U, window = 8U;
    std::array<float, channels * (history + window)> tape{};
    for (unsigned i = 0U; i < tape.size(); ++i) tape[i] = static_cast<float>(i) - 8.0F;
    tape[6] = -0.0F;
    const auto* checkpoint = tape.data();
    const auto* output_rows = checkpoint + history * channels;
    for (unsigned keep = 0U; keep <= window; ++keep) {
        const auto expected = std::span(tape).subspan(keep * channels, history * channels);
        for (unsigned i = 0U; i < expected.size(); ++i) {
            const auto value = se::resident_history_value(checkpoint, output_rows, expected.size(), channels, keep, i);
            check(std::bit_cast<std::uint32_t>(value) == std::bit_cast<std::uint32_t>(expected[i]),
                  "resident prefix history keeps scalar tape bits");
        }
    }
}

void resident_transaction_test() {
    const ex::ResidentDraftVerifyInput input{
        .lease = {3U, 4U, 1U}, .frontier = 15U, .anchor = 9U, .context = 23U,
        .remaining = 4U, .tap_frontier = 13U, .window = 8U, .stops = {{12U}}, .stop_count = 1U};
    const std::array<std::uint32_t, 3> proposals{10U, 11U, 12U};
    const std::array<std::uint32_t, 4> ids{9U, 10U, 11U, 12U};
    se::ResidentVerifyMetadata metadata{};
    const std::array<std::pair<std::uint32_t, float>, 3> sampled{{{10U, 1.0F}, {11U, 1.0F}, {12U, 1.0F}}};
    for (const auto convention : {se::LinearVerifyRows::exclusive_pending, se::LinearVerifyRows::inclusive_valid}) {
        check(se::prepare_resident_verify(input, 8U, 8U, proposals.data(), 3U, convention, metadata),
              "resident verify did not admit the fitting prefix");
        const auto original = se::linear_verify_step({8U, 15U, 1U, 4U, convention}, ids);
        check(std::memcmp(&original, &metadata.step, sizeof(original)) == 0, "resident step differs from eager builder");
        check(metadata.tap_first == 13U && metadata.tap_end == 15U && metadata.draft_key_first == 8U &&
              metadata.draft_key_end == 23U && metadata.verify_key_limits[3] == 11U &&
              metadata.verify_key_limits[4] == 0U, "resident attention ranges or padding");
        metadata.step.row[ex::kStepMaxRows - 1U].token = 99U;
        check(se::prepare_resident_verify_from(input, 8U, 8U, static_cast<std::uint32_t>(sampled.size()), convention,
                   metadata, [&](std::uint32_t row) { return sampled[row].first; }) &&
              std::memcmp(&original, &metadata.step, sizeof(original)) == 0,
              "projected draft IDs changed the descriptor or retained a stale padding row");
    }
    for (std::uint32_t rejected = 0; rejected < proposals.size(); ++rejected) {
        std::array<se::ResidentVerifyPick, 4> picks{{{10U, true}, {11U, true}, {12U, true}, {13U, false}}};
        picks[rejected] = {22U, false};
        const auto out = se::decide_resident_verify(input, metadata, picks.data());
        check(out.keep == rejected + 1U && out.accepted == rejected && out.ids[rejected] == 22U && !out.stop,
              "resident decision did not retain the first rejected row and pending correction");
    }
    const std::array<se::ResidentVerifyPick, 4> picks{{{10U, true}, {11U, true}, {12U, true}, {13U, false}}};
    const auto stopped = se::decide_resident_verify(input, metadata, picks.data());
    check(stopped.keep == 3U && stopped.stop, "EOS must retain the producing input without the later bonus");
    auto reused = stopped;
    se::decide_resident_verify_into(input, metadata, reused, [&](std::uint32_t row) {
        return row == 1U ? se::ResidentVerifyPick{} : picks[row];
    });
    check(reused.status == ex::ResidentDraftVerifyStatus::invalid && ex::same_resident_pass(input.lease, reused.lease) &&
          reused.frontier == input.frontier && reused.keep == 0U && reused.proposed == 0U && reused.accepted == 0U &&
          !reused.stop && std::ranges::all_of(reused.ids, [](const auto id) { return id == 0U; }),
          "an invalid pick after an accepted draft did not clear the reused reply");
    se::ResidentVerifyTransaction transaction(input);
    transaction.submit();
    auto stale = stopped;
    ++stale.lease.generation;
    check(!transaction.observe(stale) && transaction.observe(stopped), "a recycled slot result was observed");
    std::uint32_t applied = 99U;
    const auto& committed = transaction.commit(2U, true, [&](std::uint32_t keep) { applied = keep; });
    check(applied == 2U && committed.keep == 2U && committed.frontier == 17U && committed.ids[1] == 11U &&
          committed.ids[2] == 0U && committed.stop, "host stop publication did not trim the prefix");
    rejects<std::logic_error>([&] { (void)transaction.commit(1U, false, [](std::uint32_t) {}); }, "published twice");

    se::ResidentVerifyTransaction restored(input);
    restored.submit();
    restored.restore([&] { applied = 0U; });
    check(applied == 0U && restored.state() == se::ResidentVerifyTransaction::State::restored,
          "failed window did not permit a restored fallback");
    se::ResidentVerifyTransaction uncertain(input);
    uncertain.submit();
    check(uncertain.observe(stopped), "commit failure fixture failed to observe its output");
    rejects<std::runtime_error>([&] {
        (void)uncertain.commit(3U, false, [](std::uint32_t) { throw std::runtime_error("lost acknowledgement"); });
    }, "commit failure did not propagate");
    check(uncertain.state() == se::ResidentVerifyTransaction::State::retired, "ambiguous commit must retire the slot");
    check(!se::prepare_resident_verify(input, 8U, 9U, proposals.data(), 3U, se::LinearVerifyRows::inclusive_valid,
                                       metadata) && metadata.step.h.valid_mask == 0U,
          "context overflow retained a valid descriptor");
}

}  // namespace

int main() {
    try {
        plan_test();
        linear_descriptor_test();
        greedy_test(false);
        greedy_test(true);
        proposal_parity();
        retry_test();
        resident_transaction_test();
        resident_history_test();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL B1 draft verify runner: %s\n", error.what());
        return 1;
    }
}
