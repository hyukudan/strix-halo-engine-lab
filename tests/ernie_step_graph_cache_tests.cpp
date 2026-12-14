// ERNIE rank step-graph cache (src/ernie/hip/step_graph_cache.hpp), host only, on a fake backend that models stream capture
// (launches go to the capture, not the device; the work's host side effects happen either way), in-place update (refused
// on a topology change or on demand), instantiation and launch. Checked: the lifecycle (warm-up, capture, replays), the
// device sees exactly the eager launch sequence (same kernels, same arguments, same order: the EXACT contract) whatever
// the runtime refuses, a refused update never launches stale arguments, a refused capture rewinds the host state before
// its eager rerun, eviction under a small limit, the STRIX_SERVE_FORWARD_GRAPHS=0 opt-out, and the route counters.
#include "ernie/hip/step_graph_cache.hpp"
#include "strix/serve/forward_graphs.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g = strix::ernie::device::graph;
namespace pr = strix::ernie::pair;
namespace ex = strix::exec;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Launch {
    std::uint32_t kernel = 0U, arg = 0U;  // kernel: topology; arg: a per-step host scalar (a position, a slot pointer)
    bool operator==(const Launch&) const = default;
};
using Launches = std::vector<Launch>;

struct FakeGraph {
    Launches nodes;
};
struct FakeExec {
    Launches nodes;
};

class FakeBackend {
public:
    using Graph = FakeGraph*;
    using Exec = FakeExec*;

    template <class Work>
    Graph capture(Work& work) {
        ++capture_calls;
        Launches recorded;
        sink_ = &recorded;
        try {
            work();
        } catch (...) {
            sink_ = nullptr;
            throw;
        }
        sink_ = nullptr;
        if (refuse_capture) return nullptr;
        ++live_graphs;
        return new FakeGraph{std::move(recorded)};
    }
    Exec instantiate(Graph graph) noexcept {
        if (refuse_instantiate) return nullptr;
        ++live_execs;
        return new FakeExec{graph->nodes};
    }
    bool update(Exec exec, Graph graph) noexcept {
        ++update_calls;
        if (refuse_update || exec->nodes.size() != graph->nodes.size()) return false;
        for (std::size_t i = 0; i < graph->nodes.size(); ++i)
            if (exec->nodes[i].kernel != graph->nodes[i].kernel) return false;  // a topology the key did not separate
        exec->nodes = graph->nodes;
        return true;
    }
    void launch(Exec exec) {
        device.insert(device.end(), exec->nodes.begin(), exec->nodes.end());
    }
    void destroy(Graph graph) noexcept {
        --live_graphs;
        delete graph;
    }
    void destroy(Exec exec) noexcept {
        --live_execs;
        delete exec;
    }

    // A kernel launch of the work: into the capture while one is open, else straight to the device (eager).
    void emit(Launch launch) {
        if (sink_) sink_->push_back(launch);
        else device.push_back(launch);
    }

    Launches device;  // what the device executed, in order
    bool refuse_capture = false, refuse_instantiate = false, refuse_update = false;
    int live_graphs = 0, live_execs = 0;
    unsigned capture_calls = 0U, update_calls = 0U;

private:
    Launches* sink_ = nullptr;
};

// A rank's layers on one lane: the host frontier advances per step (AttentionLayer::position_), the kernels take the
// position by value, and a compressor-closing step adds a pool kernel (the topology the key separates).
struct Lane {
    std::uint32_t frontier = 0U;
    std::uint32_t taps = 0U;  // a drafter tap cursor advanced on the host inside the step
};

struct Rig {
    FakeBackend backend;
    Lane lane;
    Launches reference;  // the eager launch sequence of every step run so far
    unsigned rewinds = 0U;
    bool extra_kernel = false;  // a topology change the key does not see (the update must refuse it)

    void step_launches(std::uint32_t pos, std::uint32_t rows, Launches& out) const {
        for (std::uint32_t r = 0; r < rows; ++r) out.push_back({1U, pos + r});
        if (g::closes_pool(pos, rows)) out.push_back({2U, pos});
        if (extra_kernel) out.push_back({3U, pos});
    }
    g::StepPlan plan(std::uint32_t pos, std::uint32_t rows, bool enabled = true) const {
        const g::GroupRows group{0U, pos, rows};
        g::StepInput in;
        in.first_layer = pr::kCut;
        in.last_layer = pr::kLayers;
        in.groups = std::span(&group, 1U);
        in.enabled = enabled;
        return g::plan_step(in);
    }
    g::Outcome step(g::StepGraphCache<FakeBackend>& cache, std::uint32_t rows = 1U,
                    ex::GraphRoute route = ex::GraphRoute::plain, bool enabled = true) {
        const auto pos = lane.frontier;
        step_launches(pos, rows, reference);
        const auto saved_taps = lane.taps;
        return cache.run(plan(pos, rows, enabled), route, [&] {
            if (lane.frontier != pos) throw std::logic_error("step at a stale frontier");
            Launches launches;
            step_launches(pos, rows, launches);
            for (const auto& launch : launches) backend.emit(launch);
            lane.frontier += rows;
            lane.taps += rows;
        }, [&] {
            ++rewinds;
            lane.frontier = pos;
            lane.taps = saved_taps;
        });
    }
};

// Warm-up, capture, then in-place updates: the device runs the eager sequence, the counters say so.
void lifecycle() {
    Rig rig;
    ex::RouteCounters counters;
    {
        const ex::RouteCounterScope scope(&counters);
        g::StepGraphCache<FakeBackend> cache(rig.backend, true);
        check(cache.limit() == g::kCohortExecutables, "the cohort cache holds kCohortExecutables keys");
        check(rig.step(cache) == g::Outcome::warm, "first sight of a key runs eagerly");
        check(rig.step(cache) == g::Outcome::capture, "second sight captures and instantiates");
        for (int i = 0; i < 20; ++i) check(rig.step(cache) == g::Outcome::replay, "later steps update in place and replay");
        check(rig.backend.device == rig.reference, "the device ran exactly the eager launches (same arguments, order)");
        check(rig.lane.frontier == 22U, "the host frontier advanced once per step");
        const auto& s = cache.stats();
        check(s.steps == 22U && s.warmups == 1U && s.captures == 1U && s.updates == 20U && s.launches == 21U &&
                  s.eager == 1U && s.refusals == 0U, "cache stats");
        check(rig.backend.live_graphs == 0, "every captured graph is destroyed after its update / instantiation");
    }
    check(rig.backend.live_execs == 0, "the cache destroys its executables");
    const auto& plain = counters.graphs[static_cast<std::size_t>(ex::GraphRoute::plain)];
    check(plain.captures == 1U && plain.launches == 21U && plain.replays == 20U && plain.evictions == 0U &&
              plain.recaptures == 0U, "route counters: one capture, every later launch a replay");
    check(counters.graphs[static_cast<std::size_t>(ex::GraphRoute::cohort)].launches == 0U,
          "nothing is charged to another route");
}

// A refused update (runtime refusal or an unseen topology) discards the executable and instantiates the new capture:
// the stale arguments are never launched.
void update_failure() {
    Rig rig;
    ex::RouteCounters counters;
    const ex::RouteCounterScope scope(&counters);
    g::StepGraphCache<FakeBackend> cache(rig.backend, true);
    (void)rig.step(cache);
    (void)rig.step(cache);
    rig.backend.refuse_update = true;
    check(rig.step(cache) == g::Outcome::recapture, "a refused update recaptures");
    rig.backend.refuse_update = false;
    check(rig.step(cache) == g::Outcome::replay, "the fresh executable updates again");
    rig.extra_kernel = true;  // same key, another kernel sequence
    check(rig.step(cache) == g::Outcome::recapture, "a topology the key did not separate recaptures");
    check(rig.step(cache) == g::Outcome::replay, "and replays at the new topology");
    rig.extra_kernel = false;
    check(rig.step(cache) == g::Outcome::recapture, "back to the old topology: recapture again");
    check(rig.backend.device == rig.reference, "no stale argument ever reached the device");
    check(cache.stats().update_failures == 3U && cache.stats().captures == 4U, "update failures are counted");
    check(rig.backend.live_execs == 1 && rig.backend.live_graphs == 0, "the refused executables were destroyed");
    const auto& plain = counters.graphs[static_cast<std::size_t>(ex::GraphRoute::plain)];
    check(plain.recaptures == 3U && plain.captures == 4U && plain.launches == 6U && plain.replays == 2U,
          "route counters: recaptures and captures of the refused updates");
    // Refused update and refused instantiation: nothing launches, the step reruns eagerly from a rewound frontier.
    rig.backend.refuse_update = rig.backend.refuse_instantiate = true;
    const auto rewinds = rig.rewinds;
    check(rig.step(cache) == g::Outcome::refused, "update and instantiation both refused: the step is refused");
    check(rig.rewinds == rewinds + 1U && rig.backend.live_execs == 0, "rewound, and no executable kept");
    rig.backend.refuse_update = rig.backend.refuse_instantiate = false;
    check(rig.step(cache) == g::Outcome::eager, "a refused key stays eager");
    check(rig.backend.device == rig.reference, "the eager reruns keep the launch sequence");
}

// A refused capture ran the work's host side (frontier, tap cursor) but none of its launches: rewound, then eager.
void capture_refusal() {
    Rig rig;
    g::StepGraphCache<FakeBackend> cache(rig.backend, true);
    (void)rig.step(cache);
    rig.backend.refuse_capture = true;
    check(rig.step(cache) == g::Outcome::refused, "a refused capture runs the step eagerly");
    check(rig.rewinds == 1U && rig.lane.frontier == 2U && rig.lane.taps == 2U,
          "the host state advanced once: the capture's advance was rewound");
    check(rig.backend.device == rig.reference, "the eager rerun is the only launch of the step");
    rig.backend.refuse_capture = false;
    const auto captures = rig.backend.capture_calls;
    check(rig.step(cache) == g::Outcome::eager && rig.backend.capture_calls == captures,
          "a refused key is not captured again");
    check(cache.stats().refusals == 1U && cache.stats().launches == 0U, "refusal counted, nothing launched");
}

// Under a small limit the LRU evicts; a returning key is a recapture, charged to the route in scope.
void eviction() {
    Rig rig;
    ex::RouteCounters counters;
    const ex::RouteCounterScope scope(&counters);
    g::StepGraphCache<FakeBackend> cache(rig.backend, true, 1U);
    // Positions 0.. of a lane give the open-group key; the compressor-closing step another one.
    rig.lane.frontier = pr::kPoolRows - 3U;
    for (int i = 0; i < 6; ++i) (void)rig.step(cache, 1U, ex::GraphRoute::cohort);
    check(cache.size() == 1U && rig.backend.live_execs <= 1, "the limit bounds the executables");
    const auto& cohort = counters.graphs[static_cast<std::size_t>(ex::GraphRoute::cohort)];
    check(cohort.evictions >= 2U && cohort.recaptures >= 1U && cache.lru().evictions == cohort.evictions,
          "evictions and capacity recaptures are charged to the route in scope");
    check(rig.backend.device == rig.reference, "evicted keys are warmed and captured again, never replayed stale");
}

// The shared switch: no capture, no launch, every step eager, counted as `disabled`.
void opt_out() {
    Rig rig;
    ex::RouteCounters counters;
    const ex::RouteCounterScope scope(&counters);
    g::StepGraphCache<FakeBackend> cache(rig.backend, strix::serve::forward_graphs_enabled());
    check(!cache.enabled(), "STRIX_SERVE_FORWARD_GRAPHS=0 disables the rank's step graphs");
    for (int i = 0; i < 10; ++i) check(rig.step(cache) == g::Outcome::eager, "every step eager");
    check(rig.backend.capture_calls == 0U && cache.size() == 0U, "nothing captured, no key cached");
    check(cache.stats().declines[static_cast<std::size_t>(g::Decline::disabled)] == 10U, "counted as disabled");
    check(counters.graphs[static_cast<std::size_t>(ex::GraphRoute::plain)].captures == 0U &&
              counters.graphs[static_cast<std::size_t>(ex::GraphRoute::plain)].launches == 0U,
          "the route counters stay at zero");
    check(rig.backend.device == rig.reference, "the incumbent launches");
    // An enabled cache still honours a declined plan (the plan carries the switch too).
    g::StepGraphCache<FakeBackend> on(rig.backend, true);
    check(rig.step(on, 1U, ex::GraphRoute::plain, false) == g::Outcome::eager && rig.backend.capture_calls == 0U,
          "a plan declined as disabled is eager");
}

// Declined plans run eagerly and count their reason; prompts and tap observers without a checkpoint are declined.
void declined_steps() {
    Rig rig;
    g::StepGraphCache<FakeBackend> cache(rig.backend, true);
    check(rig.step(cache, pr::kVerifyRows + 1U) == g::Outcome::eager, "a group wider than a verify window is eager");
    check(cache.stats().declines[static_cast<std::size_t>(g::Decline::prompt)] == 1U, "counted as prompt");
    const g::GroupRows group{0U, 10U, 1U};
    g::StepInput in;
    in.first_layer = 0U;
    in.last_layer = pr::kCut;
    in.groups = std::span(&group, 1U);
    in.taps = true;
    in.taps_checkpoint = false;
    check(g::plan_step(in).decline == g::Decline::taps_state, "a tap observer without a checkpoint is not recorded");
    in.taps_checkpoint = true;
    check(g::plan_step(in).records(), "with its checkpoint it is");
    check(g::decline_names[static_cast<std::size_t>(g::Decline::taps_state)] == "taps_state", "decline name");
}

// Verify windows and cohort rounds through the real plan: an 8-lane staggered cohort fits the 64-key cache with no
// eviction, and every executed launch matches the eager sequence.
void cohort_stream() {
    FakeBackend backend;
    ex::RouteCounters counters;
    const ex::RouteCounterScope scope(&counters);
    g::StepGraphCache<FakeBackend> cache(backend, true);
    constexpr std::uint32_t kLanes = 8U, kSteps = 4096U;
    std::vector<std::uint32_t> position(kLanes);
    for (std::uint32_t lane = 0; lane < kLanes; ++lane) position[lane] = 300U + lane * 37U;
    std::vector<g::GroupRows> groups(kLanes);
    Launches reference;
    for (std::uint32_t step = 0; step < kSteps; ++step) {
        for (std::uint32_t lane = 0; lane < kLanes; ++lane) groups[lane] = {lane, position[lane], 1U};
        g::StepInput in;
        in.first_layer = pr::kCut;
        in.last_layer = pr::kLayers;
        in.groups = groups;
        const auto plan = g::plan_step(in);
        const auto launches = [&](Launches& out) {
            for (const auto& group : groups) {
                out.push_back({1U, group.slot * 100000U + group.pos0});
                if (g::closes_pool(group.pos0, group.rows)) out.push_back({2U + group.slot, group.pos0});
            }
        };
        launches(reference);
        (void)cache.run(plan, ex::GraphRoute::cohort, [&] {
            Launches out;
            launches(out);
            for (const auto& launch : out) backend.emit(launch);
            for (auto& p : position) ++p;
        }, [&] { for (auto& p : position) --p; });
    }
    check(backend.device == reference, "the cohort device stream is the eager stream");
    const auto& cohort = counters.graphs[static_cast<std::size_t>(ex::GraphRoute::cohort)];
    const double rate = double(cohort.replays) / double(kSteps);
    check(cohort.evictions == 0U && cohort.recaptures == 0U && cohort.captures <= g::kCohortExecutables && rate > 0.97,
          "eight lanes: no eviction at 64 keys, > 97% replays (captures " + std::to_string(cohort.captures) + ")");
    check(cache.stats().update_failures == 0U, "the key separates every topology of the rounds");
}

void no_owner() {
    Rig rig;  // rank 1: no route-counter owner on its thread; the cache's own stats still count
    g::StepGraphCache<FakeBackend> cache(rig.backend, true);
    for (int i = 0; i < 4; ++i) (void)rig.step(cache);
    check(cache.stats().launches == 3U && cache.stats().updates == 2U, "stats without a counter owner");
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name, value);
#else
    (void)setenv(name, value, 1);
#endif
}
}  // namespace

int main() {
    set_env("STRIX_SERVE_FORWARD_GRAPHS", "0");  // read once, by opt_out(); the other cases pass `enabled` explicitly
    lifecycle();
    update_failure();
    capture_refusal();
    eviction();
    opt_out();
    declined_steps();
    cohort_stream();
    no_owner();
    if (failures) return 1;
    std::cout << "ernie_step_graph_cache_tests PASS\n";
    return 0;
}
