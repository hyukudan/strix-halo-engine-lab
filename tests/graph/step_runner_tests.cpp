#include "strix/exec/dry_capture.hpp"
#include "strix/exec/graph_runner.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/exec/width_graph_lru.hpp"
#include "strix/spec/verify/linear_verify_step.hpp"
#include "strix/serve/speculative_replay.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

// Select the CUDA API spelling and provide the one-node host runtime stand-in.
#define __CUDACC__ 1
#include "strix/device/graph_inspection.hpp"
#undef __CUDACC__

namespace {
namespace ex = strix::exec;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void native_inventory() {
    namespace native = strix::device::native;
    std::size_t count = 0;
    StubGraphNode node{cudaGraphNodeTypeKernel, {}};
    node.kernel.func = &node;
    check(native::inspect_raw_step_graph(&node, count) && count == 1U, "valid native leaf refused");
    node.kernel.blockDim.y = 0;
    check(native::inspect_segment_graph(&node) == cudaErrorInvalidValue, "invalid kernel block accepted");
    node.kind = cudaGraphNodeTypeEventRecord;
    check(!native::inspect_raw_step_graph(&node, count) && native::inspect_segment_graph(&node) == cudaSuccess,
          "events belong to segmented capture");
    node.kind = cudaGraphNodeTypeHost;
    check(native::inspect_segment_graph(&node) == cudaErrorInvalidValue, "host callback in a device segment");
    check(!native::inspect_raw_step_graph(nullptr, count), "empty capture was accepted");
}

void count_submissions() {
    ex::StepGraphSubmissions stats;
    bool refused = false;
    bool fail_launch = false;
    unsigned records = 0;
    unsigned retirements = 0;
    const auto run = [&](bool capture, unsigned rows) {
        return ex::submit_graph(capture, [&] { ++records; return !refused; }, [] { return true; }, [&] {
            if (fail_launch) throw std::runtime_error("uncertain submission");
            stats.submitted(901U, rows);
        }, [&] { ++retirements; });
    };
    refused = true;
    check(!run(true, 1U) && stats.launches == 0 && retirements == 1U, "declined capture submitted work");
    refused = false;
    check(run(true, 1U) && run(false, 2U), "capture and subsequent replay refused");
    check(records == 2U && stats.launches == 2U && stats.nodes == 1802U && stats.rows == 3U,
          "graph submissions and graph nodes reported as the same quantity");
    fail_launch = true;
    try {
        (void)run(false, 3U);
        check(false, "launch error must propagate");
    } catch (const std::runtime_error&) {
        check(stats.launches == 2U && stats.rows == 3U && retirements == 2U, "uncertain launch counted as success");
    }
}

// Single-stream fake driver. Capture records addresses and commands only. The work at each
// launch reads a fresh input and copies the resulting rows into its captured tape destination.
struct Runtime {
    using Tape = std::array<std::uint32_t, 2>;
    std::array<Tape*, ex::kStepMaxRows> tapes{};
    Tape result{};
    ex::StepBlock device{};
    bool decline{}, throw_on_launch{};
    unsigned records{}, uploads{}, launches{};

    template <class Work>
    bool capture(int, unsigned at, Work& work) {
        ++records;
        if (decline) return false;
        tapes[at] = work();
        return true;
    }
    void discard(unsigned at) noexcept { tapes[at] = nullptr; }
    void publish(int, const ex::StepBlock& block) {
        ++uploads;
        device = block;
    }
    void launch(int, unsigned at) {
        if (throw_on_launch) throw std::runtime_error("uncertain fake submission");
        ++launches;
        for (unsigned i = 0; i < device.h.rows; ++i)
            result[i] = device.row[i].position + device.row[i].token;
        *tapes.at(at) = result;
    }
};

void graph_policy() {
    using Mode = ex::GraphMode;
    using Draft = ex::GraphDraftMode;
    ex::GraphPolicy policy{"hip", "gfx1151", 1U, Draft::target_only, true};
    auto decision = ex::resolve_graph_mode(policy);
    check(decision.requested == Mode::automatic && decision.effective == Mode::eager &&
          decision.reason == "hip-gfx1151-c1-target-eager", "serial target policy");
    policy.draft_mode = Draft::speculative;
    decision = ex::resolve_graph_mode(policy);
    check(!decision.enabled() && decision.reason == "hip-gfx1151-c1-speculative-eager", "serial draft policy");
    policy.requested = Mode::graph;
    check(ex::resolve_graph_mode(policy).enabled(), "explicit graph lost to auto");
    for (auto other : {ex::GraphPolicy{"hip", "gfx1151", 2U, Draft::target_only, true},
                       ex::GraphPolicy{"hip", "gfx950", 1U, Draft::speculative, true},
                       ex::GraphPolicy{"cuda", "sm_120a", 1U, Draft::target_only, true}}) {
        for (bool enabled : {false, true}) {
            other.incumbent_enabled = enabled;
            decision = ex::resolve_graph_mode(other);
            check(decision.enabled() == enabled && decision.reason == "incumbent-default", "changed incumbent");
        }
    }

    for (auto flag : {"--no-graph", "--no-graphs"}) {
        auto preset = policy;
        check(preset.consume_veto(flag) && !preset.consume_veto("--no-graphs-extra"), "veto parsing");
        preset.requested = Mode::graph;
        decision = ex::resolve_graph_mode(preset);
        check(decision.requested == Mode::graph && !decision.enabled() && decision.reason == "explicit-graph-veto",
              "preset overrode veto");
        Runtime rt;
        Runtime::Tape tape{};
        auto work = [&] { return &tape; };
        ex::StepGraphRunner<> runner;
        const auto block = strix::session::linear_verify_step(
            {2U, 8U, 0U, 0U, strix::session::LinearVerifyRows::inclusive_valid}, std::array{17U, 23U});
        const auto run = [&](bool enabled) { return runner.run(rt, 0, enabled, true, block, {}, work); };
        check(!run(decision.enabled()) && !rt.records && !rt.launches, "veto allowed capture");
        check(run(true) && !run(decision.enabled()) && rt.records == 1U && rt.launches == 1U,
              "veto allowed cached replay");
    }
}

void replay_windows() {
    ex::StepGraphRunner<Runtime::Tape*> runner{ex::GraphRows::inclusive_window};
    Runtime rt;
    Runtime::Tape first{}, second{};
    auto* destination = &first;
    auto work = [&] { return destination; };
    auto block = strix::session::linear_verify_step(
        {2U, 8U, 0U, 0U, strix::session::LinearVerifyRows::inclusive_valid}, std::array{17U, 23U});
    const auto run = [&] { return runner.run(rt, 0, true, true, block, destination, work); };
    check(run() && first == Runtime::Tape{25, 32}, "initial window tape");
    block.row[0].position = 11;
    block.row[0].token = 4;
    block.row[1].position = 12;
    block.row[1].token = 7;
    check(run() && first == Runtime::Tape{15, 19} && rt.records == 1 && rt.uploads == 2,
          "replay must refresh tape and descriptor");
    destination = &second;
    block.row[0].token = 77;
    check(run() && second == Runtime::Tape{88, 19} && first == Runtime::Tape{15, 19} && rt.records == 2,
          "rebind moved tape without touching the old owner");
    block.h.valid_mask = 0;
    try {
        (void)run();
        throw std::runtime_error("invalid header reached replay");
    } catch (const std::invalid_argument&) {}
    check(rt.launches == 3 && rt.uploads == 3, "invalid header submitted work");
    block.h.valid_mask = 3;
    block.row[1].slot = 1;
    try {
        (void)run();
        throw std::runtime_error("cross-slot verify window reached replay");
    } catch (const std::invalid_argument&) {}
    block.row[1].slot = 0;
    runner.invalidate(rt);
    rt.decline = true;
    check(!run() && !run() && rt.records == 3 && rt.uploads == 3 && rt.launches == 3,
          "declined width should remain eager prior to submission");
    destination = &first;
    rt.decline = false;
    check(run() && rt.records == 4, "new baked binding should retry capture");
    rt.throw_on_launch = true;
    bool threw = false;
    try { (void)run(); } catch (const std::runtime_error&) { threw = true; }
    check(threw && runner.policy().failed(2) && !run(), "uncertain launch must propagate");
    runner.reset(rt);
    rt.throw_on_launch = false;
    check(run(), "reset should retry failed capture");
    runner.reset(rt);
    auto broken = [&]() -> Runtime::Tape* { throw std::logic_error("could not record"); };
    try {
        (void)runner.run(rt, 0, true, true, block, destination, broken);
        throw std::runtime_error("failed recording reached launch");
    } catch (const std::logic_error&) {}
    check(!rt.tapes[1] && runner.policy().failed(2), "partially recorded graph was retained");
}

void replay_cohort_epilogues() {
    ex::StepGraphRunner<Runtime::Tape*, ex::BasicWidthReplayPolicy<4U>> runner;
    Runtime rt;
    Runtime::Tape picks{}, scores{};
    auto* destination = &picks;
    auto work = [&] { return destination; };
    const std::array lanes{ex::CohortLane{0U, 1U, 2U}, ex::CohortLane{1U, 3U, 4U}};
    const auto full = ex::make_cohort_step(lanes, 2U, 2U, 8U);
    const auto padded = ex::make_cohort_step(std::span(lanes).first(1U), 2U, 2U, 8U);
    check(runner.run(rt, 0, true, true, padded, destination, work), "padded picks capture");
    destination = &scores;
    check(runner.run(rt, 0, true, true, full, destination, work, 2U), "scored capture");
    destination = &picks;
    check(runner.run(rt, 0, true, true, full, destination, work) && picks == Runtime::Tape{3U, 7U},
          "score entry evicted greedy picks from the bucket");
    runner.erase(rt, 2U);
    destination = &scores;
    check(runner.run(rt, 0, true, true, padded, destination, work, 2U) && rt.records == 2U,
          "dropping a bucket entry affected its peer");
    destination = &picks;
    check(runner.run(rt, 0, true, true, full, destination, work) && rt.records == 3U,
          "dropped startup entry did not lazily capture again");
}

void replay_stream_programs() {
    ex::StepGraphRunner<Runtime::Tape*> runner{ex::StreamGraphPrograms{{2U, 1U}}};
    Runtime rt;
    Runtime::Tape single_reply{}, two_reply{};
    auto* reply = &single_reply;
    auto work = [&] { return reply; };
    auto single = strix::session::linear_verify_step(
        {2U, 8U, 0U, 0U, strix::session::LinearVerifyRows::inclusive_valid}, std::array{17U, 23U});
    auto two = ex::make_cohort_step(std::array{ex::CohortLane{1U, 7U, 8U}, ex::CohortLane{2U, 10U, 20U}},
                                    2U, 3U, 100U);
    const auto run = [&](const ex::StepBlock& block, std::uint32_t streams) {
        return runner.run_for_streams(rt, 0, true, true, block, reply, work, streams);
    };
    check(!runner.run(rt, 0, true, true, single, reply, work), "width entry point used the stream table");
    check(!run(single, 0U) && !run(single, 3U) && !run(single, 2U) && !run(two, 1U),
          "unlisted count or wrong slot grouping reached capture");
    check(rt.records == 0 && rt.uploads == 0 && rt.launches == 0, "a declined shape reached the device");

    check(run(single, 1U) && single_reply == Runtime::Tape{25U, 32U}, "one stream, two rows was not recorded");
    reply = &two_reply;
    check(run(two, 2U) && two_reply == Runtime::Tape{15U, 30U}, "two streams, one row each was not recorded");
    reply = &single_reply;
    single.row[0].token = 31U;
    single.row[1].token = 32U;
    check(run(single, 1U) && single_reply == Runtime::Tape{39U, 41U} && rt.records == 2 && rt.uploads == 3,
          "equal physical widths aliased or replay did not read its new descriptor");
    single.h.valid_mask = 1U;
    single.row[1].flags = 0U;
    check(!run(single, 1U) && rt.uploads == 3, "a padded window fit a rectangular program");

    reply = &two_reply;
    rt.throw_on_launch = true;
    bool threw = false;
    try { (void)run(two, 2U); } catch (const std::runtime_error&) { threw = true; }
    rt.throw_on_launch = false;
    check(threw && runner.policy().failed(2U) && runner.policy().ready(1U) && !run(two, 2U),
          "failed launch did not stay isolated to its stream count");
    runner.reset(rt);
    check(run(two, 2U) && rt.records == 3, "reset did not restore stream program eligibility");

    bool invalid_table = false;
    try {
        const ex::StepGraphRunner invalid{ex::StreamGraphPrograms{{0U, ex::kStepMaxRows}}};
        (void)invalid;
    } catch (const std::invalid_argument&) { invalid_table = true; }
    check(invalid_table, "table accepted a physical width the descriptor cannot hold");
}

void replay_wide_table() {
    struct TableRuntime {
        std::array<ex::CohortTableRow, ex::kCohortTableMaxRows> input{};
        unsigned records = 0U, launches = 0U, written = 0U;
        std::uint32_t last_position = 0U;
        bool capture(int, unsigned, void (*&work)()) {
            ++records;
            work();
            return true;
        }
        void publish(int, const ex::CohortTableSubmission& table) {
            std::ranges::copy(table.rows, input.begin());
        }
        void discard(unsigned) noexcept {}
        void launch(int, unsigned at) {
            ++launches;
            written = 0U;
            const auto view = ex::cohort_table_lane_view(input.data(), nullptr, 3U, at + 1U);
            for (unsigned row = 0U; row <= at; ++row) {
                if (!strix::state::lane_writes(view, row)) continue;
                ++written;
                last_position = strix::state::lane_position(view, row);
            }
        }
    };
    using Policy = ex::BasicWidthReplayPolicy<ex::kCohortTableMaxRows>;
    ex::StepGraphRunner<ex::CohortProgramKey, Policy> runner;
    TableRuntime runtime;
    auto record = static_cast<void (*)()>([] {});
    const ex::CohortProgramKey key{.width = 512U, .step = ex::CohortStepClass::mixed};
    std::array<ex::CohortTableRow, 512U> host{};
    const std::array<std::uint32_t, 320U> tokens{};
    const std::array first{ex::CohortWindow{0U, 17U, 300U, true}};
    auto table = ex::fill_cohort_window_table(host, first, std::span(tokens).first(300U), 3U, 1024U);
    check(runner.run_table(runtime, 0, true, true, table, key, record), "wide table failed to capture");
    check(runtime.written == 300U && runtime.last_position == 316U, "first wide table published incorrectly");
    const std::array next{ex::CohortWindow{2U, 101U, 280U, false}, ex::CohortWindow{1U, 701U, 40U, true}};
    table = ex::fill_cohort_window_table(host, next, tokens, 3U, 1024U);
    check(runner.run_table(runtime, 0, true, true, table, key, record), "wide table failed to replay");
    check(runtime.records == 1U && runtime.launches == 2U && runtime.written == 320U &&
          runtime.last_position == 740U, "metadata change recaptured or wrote padding");
}

void wide_round_replay() {
    namespace serve = strix::serve;
    using Result = serve::SpeculativeReplayResult;
    struct Key {
        unsigned width, draft_lanes;
        bool operator==(const Key&) const = default;
    };
    struct Graph {
        unsigned captures = 0U;
        [[nodiscard]] unsigned instantiations() const noexcept { return captures; }
    };
    serve::SpeculativeReplayCache<Key, Graph, 9U> cache;
    unsigned captures = 0U, replays = 0U;
    const auto submit = [&](Key key, bool succeeds = true, bool recapture = false) {
        return cache.submit_bound(key, [](const auto& a, const auto& b) { return a.width == b.width; },
            [&](Graph& graph) {
                if (graph.captures != 0U && !recapture) {
                    ++replays;
                    return true;
                }
                if (succeeds) {
                    ++captures;
                    ++graph.captures;
                }
                return succeeds;
            });
    };
    for (const auto width : {16U, 64U, 128U, 256U, 512U}) {
        check(submit({width, width / 8U}) == Result::capture, "one capture per wide verify bucket");
        check(submit({width, width / 8U}) == Result::replay, "wide verify bucket replays");
        check(submit({width, width / 4U}) == Result::binding_mismatch, "incompatible geometry preserves the capture");
        check(submit({width, width / 8U}) == Result::replay, "first binding survives mismatched work");
    }
    check(captures == 5U && replays == 10U, "wide capture and replay counters");
    check(submit({512U, 64U}, true, true) == Result::capture,
          "an already-installed entry must report a backend recapture");
    check(submit({32U, 4U}, false) == Result::capture_failed && submit({32U, 4U}, false) == Result::capture_failed &&
          submit({32U, 4U}) == Result::unavailable,
          "a failed width is retried once per launch epoch, then stays eager");
    cache.reset(1U);
    check(submit({32U, 4U}) == Result::capture, "new launch epoch discards the stale binding");
}

void keyed_widths() {
    using Kind = ex::WidthGraphKind;
    struct Key {
        ex::WidthGraphShape shape;
        unsigned generation;
        bool operator==(const Key&) const = default;
    };
    struct Programs {
        const ex::StepBlock* scratch = nullptr;
        unsigned tag = 0;
    };
    ex::WidthGraphLru<Key, Programs, 2U * ex::kWidthGraphCacheEntries> cache(ex::kWidthGraphCacheEntries);
    ex::StepBlock device{}, staging{};
    constexpr auto descriptor_bytes = ex::width_graph_descriptor_bytes<ex::StepBlock>();
    const auto submit = [&](Key key, unsigned tag) {
        // The descriptor for R=1 is the same allocation used by every capture.
        staging.h.rows = key.shape.rows;
        device = staging;
        auto& programs = cache.touch(key);
        if (!programs.scratch) programs = {&device, tag};
        check(programs.scratch == &device && programs.scratch->h.rows == key.shape.rows &&
              sizeof(device) + sizeof(staging) == 2U * descriptor_bytes, "width cache grew descriptor scratch");
        return programs.tag;
    };
    const Key decode{{Kind::decode, 1U, 1U}, 0U};
    check(submit(decode, 1U) == 1U, "R=1 missed the cache");
    for (unsigned width = 2U; width <= 8U; ++width) {
        const Key verify{{Kind::verify, width, 1U}, 0U};
        check(submit(verify, width) == width, "verify width aliased another key");
    }
    check(cache.size() == ex::kWidthGraphCacheEntries, "verify widths did not fill the cache");
    const auto resident = [&](const Key& key) {
        return cache.most_recent_if([&](const Key& candidate) { return candidate == key; }) != nullptr;
    };
    check(submit(decode, 99U) == 1U, "R=1 hit did not preserve executable");
    const Key cohort{{Kind::cohort, 8U, 8U}, 0U};
    check(submit(cohort, 10U) == 10U && resident(decode) && !resident({{Kind::verify, 2U, 1U}, 0U}),
          "first eviction did not retire the least recently used shape");
    const Key wider_tiles{{Kind::cohort, 8U, 8U, 2U}, 0U};
    check(submit(wider_tiles, 11U) == 11U && resident(cohort) && !resident({{Kind::verify, 3U, 1U}, 0U}),
          "same rows and lanes with different tiles aliased or evicted the wrong shape");
    const Key fewer_lanes{{Kind::cohort, 8U, 4U, 2U}, 0U};
    check(submit(fewer_lanes, 12U) == 12U && resident(wider_tiles), "same rows and tiles with different lanes aliased");
    const Key rebound{fewer_lanes.shape, 1U};
    check(submit(rebound, 13U) == 13U && submit(fewer_lanes, 99U) == 12U, "binding generation aliased");
    check(cache.size() == ex::kWidthGraphCacheEntries, "cache capacity grew on eviction");
    // Selective erase (an evicted lane's bindings): only matching keys lose their programs; the others keep theirs
    // and the freed entries are reused before any eviction.
    check(cache.erase_if([](const Key& key) { return key.generation == 1U; }) == 1U &&
          cache.size() == ex::kWidthGraphCacheEntries - 1U && submit(fewer_lanes, 99U) == 12U &&
          submit(cohort, 99U) == 10U, "erase_if dropped a key it did not match");
    check(submit(rebound, 14U) == 14U && cache.size() == ex::kWidthGraphCacheEntries && resident(fewer_lanes),
          "an erased binding replayed a stale executable or its entry was not reused");
    cache.clear();
    check(cache.size() == 0U && submit(decode, 99U) == 99U, "clear retained an executable");

    cache.reset_limit(2U * ex::kWidthGraphCacheEntries);
    check(cache.size() == 0U, "resizing retained a stale executable");
    for (unsigned slot = 0U; slot < 2U; ++slot)
        for (unsigned width = 2U; width < 2U + ex::kWidthGraphCacheEntries; ++width)
            check(submit({{Kind::verify, width, 1U}, slot}, 100U * slot + width) == 100U * slot + width,
                  "physical slot binding aliased another key");
    check(cache.size() == 2U * ex::kWidthGraphCacheEntries && resident({{Kind::verify, 2U, 1U}, 0U}),
          "secondary slot warmup evicted a first-slot executable");
}

void dry_arguments() {
    ex::StepBlock descriptor{};
    Runtime::Tape tape{};
    struct Args {
        const ex::StepRow* row;
        Runtime::Tape* output;
    };
    const auto bind = [&](bool capture_token) {
        ex::Program program;
        program.key.rows = 2;
        const auto add = [&](const auto& value) {
            ex::BoundLaunch leaf;
            leaf.entry = "stage";
            leaf.args_offset = static_cast<std::uint32_t>(program.args.size());
            const auto bytes = std::as_bytes(std::span(&value, 1U));
            leaf.args_bytes = static_cast<std::uint32_t>(bytes.size());
            program.args.insert(program.args.end(), bytes.begin(), bytes.end());
            program.launches.push_back(std::move(leaf));
        };
        add(Args{descriptor.row, &tape});
        add(capture_token ? descriptor.row[1].token : 99U);
        return program;
    };
    for (const bool capture_token : {false, true}) {
        descriptor.row[1].token = 8;
        const auto before = bind(capture_token);
        descriptor.row[1].token = 77;
        bool different = false;
        try { ex::verify_dry_capture(before, bind(capture_token)); }
        catch (const std::logic_error&) { different = true; }
        check(different == capture_token, "dry walk must find a baked token");
    }
}
void retained_widths() {
    struct Pair { unsigned prefix = 0, suffix = 0; };
    ex::WidthGraphLru<unsigned, Pair, 8> cache;
    for (unsigned width = 1; width <= 8; ++width) cache.touch(width) = {width, width + 10};
    auto* eight = cache.find(8);
    auto* three = cache.find(3);
    check(eight && three && cache.find(8) == eight && !cache.find(9), "installed replay across widths");
    cache.resize_limit(2);
    check(cache.size() == 2 && cache.find(3) == three && three->suffix == 13 && cache.find(8) == eight &&
          !cache.find(7) && cache.stats().evictions == 6, "trim retains complete recent programs");
    cache.resize_limit(8);
    cache.touch(7).prefix = 17;
    check(cache.find(8) == eight && cache.stats().recaptures == 1, "grow without recapturing a hot width");
    cache.erase_if([](unsigned width) { return width == 3; });
    check(!cache.find(3) && cache.find(8) == eight, "physical invalidation is selective");
}

void lru_pressure_counters() {
    // Telemetry observes the LRU without changing it: a recapture is a miss on a key evicted for room,
    // never a cold miss or a miss after invalidation, and it is charged to the route in scope.
    ex::WidthGraphLru<unsigned, unsigned, 4U> cache(2U);
    ex::RouteCounters counters{};
    const ex::RouteCounterScope scope(&counters);
    const ex::GraphRouteScope route(ex::GraphRoute::cohort);
    const auto& stats = cache.stats();
    (void)cache.touch(1U);
    (void)cache.touch(2U);
    (void)cache.touch(2U);
    check(stats.hits == 1U && stats.misses == 2U && stats.evictions == 0U && stats.recaptures == 0U,
          "cold misses counted as pressure");
    (void)cache.touch(3U);  // evicts 1 (least recent)
    check(stats.evictions == 1U && stats.recaptures == 0U && cache.size() == 2U, "eviction not counted");
    (void)cache.touch(1U);  // 1 was evicted for room: recapture; evicts 2
    check(stats.recaptures == 1U && stats.evictions == 2U && stats.misses == 4U, "capacity recapture not classified");
    (void)cache.touch(1U);
    check(stats.hits == 2U && stats.recaptures == 1U, "a hit counted as a recapture");
    (void)cache.erase_if([](unsigned key) { return key == 2U || key == 3U; });
    (void)cache.touch(2U);  // 2 was invalidated after its eviction: cold
    check(stats.recaptures == 1U, "an invalidated key counted as a recapture");
    cache.clear();
    (void)cache.touch(5U);
    (void)cache.touch(6U);
    (void)cache.touch(7U);  // evicts 5
    cache.reset_limit(2U);  // clears: the evicted 5 is no longer pressure
    (void)cache.touch(5U);
    check(stats.recaptures == 1U, "a cleared cache kept its evicted keys");
    const auto& counts = counters.graphs[static_cast<std::size_t>(ex::GraphRoute::cohort)];
    check(counts.evictions == stats.evictions && counts.recaptures == stats.recaptures && counts.captures == 0U,
          "route counters disagree with the cache");
    check(cache.limit() == 2U, "telemetry changed the limit");
}

}  // namespace

void wide_descriptor() {
    static_assert(ex::kStepMaxRows == ex::kCohortTableMaxRows && ex::kStepMaxRows >= 512U);
    std::array<ex::CohortWindow, 64> windows{};
    std::array<std::uint32_t, 512> ids{};
    for (std::uint32_t i = 0; i < windows.size(); ++i) windows[i] = {i, 1U, 8U, true};
    for (std::uint32_t i = 0; i < ids.size(); ++i) ids[i] = (i * 13U) % 97U;
    auto block = ex::make_cohort_window_step(windows, ids, 512U, 64U, 20U);
    ex::validate_graph_rows(block);
    check(ex::step_active_rows(block) == 512U, "wide step active rows");
    check(ex::step_row_valid(block, 31U) && ex::step_row_valid(block, 32U) && ex::step_row_valid(block, 511U), "wide step validity");
    check(block.row[511].slot == 63U && block.row[511].position == 8U && block.row[511].parent == 510U, "last wide window row");
    for (unsigned row = 0U; row < ids.size(); ++row) {
        const auto& wide = block.row[row];
        const std::array solo_window{ex::CohortWindow{wide.slot, wide.position, 1U, true}};
        const auto solo = ex::make_cohort_window_step(solo_window, std::span(ids).subspan(row, 1U), 1U, 64U, 20U);
        check(wide.token == solo.row[0].token && wide.slot == solo.row[0].slot &&
              wide.position == solo.row[0].position, "M512 and M1 bind the same slot, token and position");
    }
    block = ex::make_cohort_window_step(std::span(windows).first(63), std::span(ids).first(504), 512U, 64U, 20U);
    ex::validate_graph_rows(block);
    check(ex::step_active_rows(block) == 504U && !ex::step_row_valid(block, 511U), "wide step padding");
}

int main() try {
    graph_policy();
    native_inventory();
    count_submissions();
    replay_windows();
    replay_cohort_epilogues();
    replay_stream_programs();
    replay_wide_table();
    wide_descriptor();
    wide_round_replay();
    keyed_widths();
    retained_widths();
    lru_pressure_counters();
    dry_arguments();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
