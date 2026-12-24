#include "strix/serve/cluster_handoff.hpp"
#include "strix/serve/cluster_roofline.hpp"
#include "strix/serve/replica_router.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace strix::serve;
using Mode = ClusterExecutionMode;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void near(double a, double b) { require(std::abs(a - b) < 1e-8, "wrong cost"); }

ClusterPolicy policy() {
    ClusterPolicy p;
    p.execution_identity = "fixture-v1";
    p.curve.local_ms = {10, 12, 14, 16, 18, 20, 22, 24};
    p.curve.lockstep_ms = {7, 11, 13, 16, 18, 20, 22, 24};
    p.prefill_ms_per_ktok = 100;
    p.long_prefill_tokens = 4096;
    p.prefix_credit = 0.9;
    p.min_gain = 0.03;
    return p;
}

void projection() {
    // Dimensionless fixture. Compare the shared placement estimate to the
    // independent analytical expression at every width, including odd widths.
    for (const bool moe : {false, true}) {
        strix::pair::partition::Spec model{};
        model.layers = 5;
        if (moe) {
            model.experts = 16;
            model.top_k = 2;
            model.expert_bytes = 100;
        }
        strix::pair::partition::Cluster cluster;
        cluster.rates = {100, 100};
        cluster.link = {0.5, 80};
        ClusterRoofline shape;
        shape.base.fixed_ms = 1;
        shape.base.split_bytes = moe ? 200 : 4000;
        shape.base.replicated_bytes = 200;
        shape.base.trips.resize(4);
        shape.marginal_wire_bytes = 8;
        shape.replicated_lane_bytes = 100;
        auto p = policy();
        p.curve = project_cluster_curve(model, cluster, shape, 8);
        const auto split = [&](double n) { return moe ? 2 + 80 * (1 - std::pow(0.875, n)) : 40; };
        const auto local = [&](double n) { return 3 + n + split(n); };
        for (std::uint32_t n = 1; n <= 8; ++n) {
            const auto choice = choose_cluster_mode(p, {n, true, true, false, true});
            const double a = n / 2, b = n - a;
            const double rate = 1000 * (a / local(a) + b / local(b));
            const double joint = 5 + n + split(n) / 2 + (n - 1) * 0.1;
            near(p.curve.local_ms[n - 1], local(n));
            near(choice.pair_ms, joint);
            near(choice.dp_tokens_s, rate);
            near(choice.dp_worst_ms, local(b));
            near(choice.pair_tokens_s, 1000 * n / joint);
            const bool wins = joint * 1.03 < 1000 * n / rate;
            require(choice.mode == (wins ? Mode::lockstep_pair : Mode::replicated_dp), "wrong crossover");
        }
    }
}

void physical_inputs() {
    strix::pair::partition::Spec model{};
    strix::pair::partition::Cluster cluster;
    cluster.rates = {100, 100};
    cluster.link = {1, 80};
    ClusterRoofline shape;
    shape.base.trips.resize(1);
    shape.base.fixed_ms = 1;
    auto reject = [&] {
        try { (void)project_cluster_curve(model, cluster, shape, 2); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid physical projection accepted");
    };
    for (double* field : {&cluster.rates.front(), &cluster.link.latency_ms, &cluster.link.bytes_per_ms,
                          &shape.base.trips.front().bytes, &shape.base.fixed_ms, &shape.base.split_bytes,
                          &shape.base.replicated_bytes, &shape.split_lane_bytes, &shape.replicated_lane_bytes,
                          &shape.marginal_wire_bytes, &model.expert_bytes}) {
        const double saved = *field;
        for (double value : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
            *field = value;
            reject();
        }
        *field = saved;
    }
    shape.split_lane_bytes = std::numeric_limits<double>::max();
    reject();
    shape.split_lane_bytes = shape.base.fixed_ms = cluster.link.latency_ms = 0;
    reject();
    shape.base.trips.front().bytes = 10;
    cluster.link.bytes_per_ms = 0;
    reject();
}

void split_prices() {
    auto p = policy();
    for (bool monotone : {false, true}) {
        p.curve = monotone ? ClusterCurve{{10, 20, 21, 40}, {0, 0, 0, 18}}
                           : ClusterCurve{{4, 12, 5, 20}, {0, 0, 0, 8}};
        validate_cluster_policy(p);
        ClusterDemand d{4, true, true, false, true};
        for (auto limits : {std::array<std::uint64_t, 2>{4, 4}, {1, 3}, {3, 1}}) {
            d.local_limits = limits;
            const auto best = choose_cluster_mode(p, d);
            require(best.mode == Mode::replicated_dp, "missed 1+3");
            near(best.dp_tokens_s, monotone ? 100 + 3000. / 21 : 850);
            near(best.dp_worst_ms, monotone ? 21 : 5);
        }
        d.local_limits = {2, 2};
        require(choose_cluster_mode(p, d).mode == Mode::lockstep_pair, "priced infeasible split");
    }
}

void decisions() {
    auto p = policy();
    validate_cluster_policy(p);
    auto j = cluster_policy_json(p);
    require(cluster_policy_json(parse_cluster_policy(parse_json_unique(j.dump()))).dump() == j.dump(), "price round trip");
    for (const auto& [key, value] : Json::Object{{"profile", "unsafe"}, {"min_gain", -1}, {"unknown", 1},
             {"prefill_ms_per_ktok", 1e300}, {"lockstep_ms", Json::Array{1e-300}},
             {"prefix_credit", 2}, {"local_ms", Json::Array{0}}, {"long_prefill_tokens", 0}, {"version", 0},
             {"memory_fit_single_node", false}, {"execution_identity", "a\nb"}}) {
        auto bad = cluster_policy_json(p);
        bad.set(key, value);
        bool refused = false;
        try { (void)parse_cluster_policy(bad); } catch (const std::exception&) { refused = true; }
        require(refused, "invalid price admitted");
    }
    const auto price = cluster_admission_cost(p, {1, 200, 1000, 1200, 4});
    near(price.prefix_saved_ms, 999 * 0.09);
    near(price.ms, 120 - price.prefix_saved_ms + 4 * (12 + 2));
    ClusterDemand d{1, true, true, false, true};
    d.output_tokens = 64;
    const auto mode = [&] { return choose_cluster_mode(p, d).mode; };
    require(mode() == Mode::lockstep_pair, "joint lane");
    d.prefix_saved_ms = 250;
    require(mode() == Mode::local_single, "prefix dominates");
    d.prefix_saved_ms = 0;
    d.can_split = false;
    require(mode() == Mode::local_single, "split absent");
    d.can_split = true;
    d.lockstep_exact = false;
    require(mode() == Mode::local_single, "non-exact pair");
    p.tier = strix::profile::Name::fast;
    require(mode() == Mode::lockstep_pair, "qualified tier");
    d.requests = 2;
    require(mode() == Mode::replicated_dp, "split");
    d.prefill_pressure = true;
    require(mode() == Mode::asymmetric_dp_with_prefill_offload, "long prompt");
    d.prefill_pressure = false;
    d.requests = 9;
    require(mode() == Mode::replicated_dp, "cannot extrapolate pair");
    d.requests = 2;
    for (const bool incumbent : {false, true}) {
        d.pair_active = incumbent;
        for (int tick = 0; tick < 100; ++tick) {
            p.curve.lockstep_ms[1] = tick % 2 ? 10.1 : 9.9;
            const auto decision = choose_cluster_mode(p, d);
            require(decision.held && (decision.mode == Mode::lockstep_pair) == incumbent, "flapping");
        }
    }
    p = policy();
    d = {1, true, true, false, true};
    d.prompt_tokens = 32768;
    d.output_tokens = 64;
    require(mode() == Mode::local_single, "joint prefill unpriced");
    p.pair_prefill_ms_per_ktok = 150;
    require(mode() == Mode::local_single, "slow joint prefill");
    p.pair_prefill_ms_per_ktok = 50;
    require(mode() == Mode::lockstep_pair, "measured joint prefill");
    p.curve.lockstep_ms[0] = 10.1;
    require(mode() == Mode::local_single, "prefill qualified losing decode");
    // Decoupled window_ring prefill + independent decode (opt-in).
    {
        // Default-off JSON omits allow_ring_prefill_dp_decode; legacy JSON without the key parses cleanly.
        require(!cluster_policy_json(p).find("allow_ring_prefill_dp_decode"),
                "default-off policy emitted allow_ring_prefill_dp_decode");
        const auto legacy = parse_cluster_policy(parse_json_unique(cluster_policy_json(p).dump()));
        require(!legacy.allow_ring_prefill_dp_decode, "legacy JSON enabled ring prefill");

        const auto off = choose_cluster_mode(p, d);
        require(off.mode == Mode::local_single && !off.prefill_ring, "incumbent refusal leaked");
        ClusterCounters off_counters;
        off_counters.record(off);
        require(!off_counters.json().find("last")->find("prefill_ring"),
                "counters emitted prefill_ring when false");

        p.allow_ring_prefill_dp_decode = true;
        const auto on_json = cluster_policy_json(p);
        const auto* on_flag = on_json.find("allow_ring_prefill_dp_decode");
        require(on_flag && on_flag->as_bool(), "enabled policy omitted allow_ring_prefill_dp_decode");
        require(parse_cluster_policy(parse_json_unique(on_json.dump())).allow_ring_prefill_dp_decode,
                "ring prefill policy round trip failed");

        // (b) Opt-in on, idle peer, long prompt, winning ring prefill, losing lockstep decode.
        const auto on = choose_cluster_mode(p, d);
        require(on.mode == Mode::local_single && on.prefill_ring &&
                on.reason == "ring_prefill_dp_decode", "decoupled ring prefill missed");
        ClusterCounters on_counters;
        on_counters.record(on);
        const auto on_counters_json = on_counters.json();
        const auto* emitted_ring = on_counters_json.find("last")->find("prefill_ring");
        require(emitted_ring && emitted_ring->as_bool(), "counters omitted prefill_ring when true");

        // Requires positive lockstep_ms[0].
        const double saved_lockstep0 = p.curve.lockstep_ms[0];
        p.curve.lockstep_ms[0] = 0;
        require(!choose_cluster_mode(p, d).prefill_ring, "unqualified lockstep_ms[0] chose ring prefill");
        p.curve.lockstep_ms[0] = saved_lockstep0;

        // Short prompt does not trigger decoupled ring prefill.
        d.prompt_tokens = p.long_prefill_tokens - 1;
        require(!choose_cluster_mode(p, d).prefill_ring, "short prompt chose ring prefill");
        d.prompt_tokens = 32768;

        // Losing ring prefill does not trigger decoupled ring prefill.
        p.pair_prefill_ms_per_ktok = 150;
        require(!choose_cluster_mode(p, d).prefill_ring, "slow ring prefill selected");
        p.pair_prefill_ms_per_ktok = 50;

        // min_gain, setup, prefix cost boundary and pair_active waiving pair_setup_ms.
        {
            auto b = p;
            b.curve.lockstep_ms[0] = 10.1;
            b.min_gain = 0.03;
            b.pair_prefill_ms_per_ktok = 50;
            ClusterDemand bd = d;
            bd.prompt_tokens = 10000; // local = 1000ms, pair = 500ms
            bd.prefix_saved_ms = 0;
            // Threshold: (setup + 500) * 1.03 < 1000 => setup < 470.8737...
            b.pair_setup_ms = 471;
            bd.pair_active = false;
            require(!choose_cluster_mode(b, bd).prefill_ring, "setup + min_gain boundary leaked");
            bd.pair_active = true;
            require(choose_cluster_mode(b, bd).prefill_ring, "pair_active did not waive setup cost");
            bd.pair_active = false;
            b.pair_setup_ms = 470;
            require(choose_cluster_mode(b, bd).prefill_ring, "setup just under boundary missed");
            bd.prefix_saved_ms = 1;
            require(!choose_cluster_mode(b, bd).prefill_ring, "prefix cost boundary leaked");
        }

        // Deadband also considers ring prefill when peer is idle (!pair_active).
        {
            auto db = p;
            db.curve.lockstep_ms[0] = 9.9; // within 3% deadband of local 10.0
            db.pair_setup_ms = 0;
            ClusterDemand dbd = d;
            dbd.prompt_tokens = 4096;
            dbd.output_tokens = 10000; // prefill delta/tok is -0.02ms, keeping total price inside deadband
            dbd.pair_active = false;
            dbd.prefix_saved_ms = 0;
            const auto deadband_on = choose_cluster_mode(db, dbd);
            require(deadband_on.mode == Mode::local_single && deadband_on.prefill_ring &&
                    deadband_on.reason == "ring_prefill_dp_decode", "deadband ring prefill missed");
            dbd.pair_active = true;
            const auto deadband_held = choose_cluster_mode(db, dbd);
            require(deadband_held.mode == Mode::lockstep_pair && deadband_held.held && !deadband_held.prefill_ring,
                    "deadband did not hold active pair");
        }

        // (c) Busy peer stays on independent replica prefill.
        d.requests = 2;
        const auto busy = choose_cluster_mode(p, d);
        require(busy.mode == Mode::replicated_dp && !busy.prefill_ring, "busy peer chose ring prefill");
    }
    p = policy();
    require(!cluster_rejoin_worthwhile(p, {1, 50, true, true}), "short rejoin");
    require(!cluster_rejoin_worthwhile(p, {100, 50, false, true}), "busy rejoin");
    require(!cluster_rejoin_worthwhile(p, {100, 50, true, false}), "early rejoin");
    require(cluster_rejoin_worthwhile(p, {100, 50, true, true}), "paid rejoin");
    p.memory_fit_single_node = false;
    p.curve.lockstep_ms.clear();
    require(mode() == Mode::sharded_required, "shard escaped");
}
ReplicaRouterOptions options(ClusterPolicy p = policy()) {
    ReplicaRouterOptions o;
    o.cluster = std::move(p);
    o.work = WorkPolicy::priced;
    o.slot_cap = o.idle_peer_guard = true;
    o.block_bytes = 16;
    return o;
}

std::array<ReplicaState, 2> workers(bool paired = false) {
    std::array<ReplicaState, 2> states{};
    for (unsigned r = 0; r < 2; ++r) {
        auto& s = states[r];
        s.healthy = true;
        s.worker_instance_id = std::to_string(r);
        s.execution_identity = "fixture-v1";
        s.capacity.slots_total = 8;
        s.routed_at_probe = 0;
        if (paired) {
            s.ownership_epoch = 0;
            s.joint = true;
            s.cluster = {"pair", r, 8, strix::profile::Name::standard, true, true};
            const auto copy = cluster_worker_from_json(cluster_worker_json(s.cluster));
            require(copy.group == "pair" && copy.rank == r && copy.can_split, "worker round trip");
        }
    }
    return states;
}

RouteRequest job(std::uint64_t prompt = 100, std::uint64_t output = 32) {
    RouteRequest r{};
    r.prompt_tokens = prompt;
    r.estimated_tokens = prompt + output;
    return r;
}

void prompt_counts() {
    RouteKeyStorage storage;
    constexpr auto path = "/v1/completions";
    constexpr auto body = R"({"prompt":[1,2,3,4,5,6,7,8],"max_tokens":12})";
    constexpr auto custom = R"({"cluster":"custom-label","capacity":{"slots_total":2}})";
    const auto incumbent = replica_state_from_status(custom);
    require(incumbent && incumbent->healthy && !replica_state_from_status(custom, true), "adaptive parser leaked");
    const auto legacy = route_request_from_http(path, {}, body, storage);
    require(legacy.prompt_tokens == 4 && legacy.estimated_tokens == 16, "incumbent estimate changed");
    const auto key = storage.prompt;
    const auto ids = route_request_from_http(path, {}, body, storage, true);
    require(ids.prompt_tokens == 8 && ids.estimated_tokens == 20 && key == storage.prompt, "token count or affinity");
    const auto text = route_request_from_http(path, {}, R"({"prompt":["abcdefghijkl"]})", storage, true);
    require(text.prompt_tokens == 4, "array of text treated as IDs");
}

void placement() {
    for (const bool paired : {false, true}) {
        auto states = workers(paired);
        std::swap(states[0], states[1]); // leader need not be the first URL
        auto p = policy();
        p.rejoin_dwell_ms = 0;
        ReplicaRouter router(2, options(p));
        const auto request = job();
        std::vector<std::size_t> owners;
        for (unsigned c = 1; c <= 16; ++c) {
            const auto r = router.place(request, states);
            require(r < 2, "admit burst");
            owners.push_back(r);
            router.first_token(r, request);
            const auto decision = router.cluster_counters().last;
            require(decision.requests == c, "shadow counted as a request");
            require(decision.mode == (c == 1 ? paired ? Mode::lockstep_pair : Mode::local_single : Mode::replicated_dp),
                    "burst crossover");
            if (paired && c == 2) router.confirm_ownership(1, false, 1);
            if (paired && c == 1) require(r == 1, "wrong leader");
            require(std::max(router.inflight(0), router.inflight(1)) == (c + 1U) / 2U, "odd placement");
        }
        require(router.place(request, states) == kNoReplica && router.last_reason() == RouteReason::saturated,
                "oversubscribed slots");
        auto control = request;
        control.holds_slot = false;
        require(router.place(control, states) < 2 && router.cluster_counters().last.requests == 16, "control charged");
        for (auto r : owners) router.finished(r, request, {true});
        require(router.inflight(0) + router.inflight(1) == 0, "slot leak");
        require(router.cluster_counters().changes == 1, "burst thrashed");
        require(router.place(request, states) < 2, "next burst");
        require(router.cluster_counters().last.mode == (paired ? Mode::lockstep_pair : Mode::local_single), "reset");
    }

    auto states = workers(true);
    auto dense = policy();
    dense.rejoin_dwell_ms = 0;
    dense.curve.lockstep_ms = {6, 6, 7, 7, 8, 8, 9, 9};
    ReplicaRouter router(2, options(dense));
    const auto request = job();
    for (unsigned c = 1; c <= 8; ++c) {
        require(router.place(request, states) == 0, "joint width lost");
        router.first_token(0, request);
        require(router.cluster_counters().last.mode == Mode::lockstep_pair, "joint not executed on leader");
    }
    require(router.place(request, states) == kNoReplica && router.last_reason() == RouteReason::saturated,
            "live multi-lane split");
    for (unsigned i = 1; i < 8; ++i) router.finished(0, request, {true});
    const auto long_job = job(32768);
    require(router.place(long_job, states) == 1 &&
            router.cluster_counters().last.mode == Mode::asymmetric_dp_with_prefill_offload, "P/D isolation");
    router.confirm_ownership(0, false, 1);
    router.finished(1, long_job);
    require(router.prefill_tokens_inflight(1) == 0, "cancelled prefill credit");
    require(router.place(request, states) == 1, "live local lane silently rejoined");
    router.finished(0, request, {true});
    router.finished(1, request);
    require(router.place(request, states) == 0 && router.cluster_counters().last.mode == Mode::lockstep_pair,
            "idle regroup");
    router.finished(0, request);
    states[1].cluster.exact = false;
    require(router.place(request, states) < 2 && router.cluster_counters().last.mode == Mode::local_single,
            "unqualified exact peer");
    states[1].cluster.group = "other";
    require(router.place(request, states) == kNoReplica, "crossed groups");
    states = workers(true);
    states[1].capacity.kv_bytes_free = 64;
    states[0].capacity.kv_bytes_free = 128;
    ReplicaRouter credit(2, options(dense));
    auto heavy = request;
    heavy.kv_bytes_required = 64;
    require(credit.place(heavy, states) == 0, "reserve joint");
    require(credit.place(heavy, states) == 1 && credit.cluster_counters().last.mode == Mode::replicated_dp,
            "shadow KV reused by joint cohort");
    states = workers();
    states[0].execution_identity = "mismatch";
    states[1].healthy = false;
    require(credit.place(request, states) == kNoReplica, "wrong price identity");

    auto sharded = policy();
    sharded.memory_fit_single_node = false;
    sharded.curve.lockstep_ms.clear();
    ReplicaRouter pinned(1, options(sharded));
    states = workers();
    require(pinned.place(request, std::span(states).first(1)) == 0 &&
            pinned.cluster_counters().last.mode == Mode::sharded_required, "shard escaped");
}

void ownership_sweep() {
    auto states = workers(true);
    auto p = policy();
    p.curve.lockstep_ms[1] = 10.1; // hold only when already joint
    p.rejoin_dwell_ms = 60000;
    ReplicaRouter router(2, options(p));
    auto request = job();
    request.kv_bytes_required = 64;
    states[0].capacity.kv_bytes_free = 256;
    states[1].capacity.kv_bytes_free = 128;
    require(router.place(request, states) == 0, "C1 joint");
    router.first_token(0, request);
    states[0].capacity.slots_busy = states[1].capacity.slots_busy = 1;
    states[0].routed_at_probe = 1;
    auto& shadow = states[1].capacity;
    shadow.shadow_slots = 1;
    shadow.shadow_kv_bytes = 64;
    shadow.kv_bytes_free = 64;
    auto split = request;
    split.local_only = true;
    require(router.place(split, states) == 1, "split proposal");
    router.finished(1, split); // refused or disconnected before ACK
    require(router.place(request, states) == 0, "status sweep forced split");
    auto choice = router.cluster_counters().last;
    require(choice.requests == 2 && choice.held && choice.mode == Mode::lockstep_pair, "shadow priced as C3");
    router.finished(0, request);
    router.confirm_ownership(0, false, 1);
    router.confirm_ownership(0, true, 0); // response for old epoch
    router.finished(0, request, {true});
    states = workers(true);
    require(router.place(job(), states) < 2 && router.cluster_counters().last.mode == Mode::local_single,
            "stale joint receipt bypassed split dwell");
    p.rejoin_dwell_ms = 0;
    p.pair_setup_ms = 100;
    ReplicaRouter cost(2, options(p));
    cost.confirm_ownership(0, false, 1);
    const auto short_request = job(1, 1);
    const auto selected = cost.place(short_request, states);
    require(selected < 2 && cost.cluster_counters().last.mode == Mode::local_single, "unpaid rejoin");
    cost.finished(selected, short_request);
    require(cost.place(job(1, 100), states) == 0 && cost.cluster_counters().last.mode == Mode::lockstep_pair,
            "paid idle rejoin declined");

    // After a confirmed split with losing lockstep decode (lockstep_ms[0] >= local_ms[0]),
    // opt-in ring prefill must still trigger once dwell elapses and emit prefill_ring: true.
    auto ring = policy();
    ring.curve.lockstep_ms[0] = 10.1;
    ring.pair_prefill_ms_per_ktok = 50;
    ring.pair_setup_ms = 0;
    ring.rejoin_dwell_ms = 0;
    const auto long_job = job(32768, 64);

    // Default-off: stays local_single without prefill_ring.
    ReplicaRouter ring_off(2, options(ring));
    ring_off.confirm_ownership(0, false, 1);
    require(ring_off.place(long_job, states) < 2, "ring_off placement failed");
    require(ring_off.cluster_counters().last.mode == Mode::local_single &&
            !ring_off.cluster_counters().last.prefill_ring &&
            !ring_off.cluster_counters().json().find("last")->find("prefill_ring"),
            "default-off split triggered ring prefill");

    // Opt-in on with dwell elapsed: reaches ring_prefill_dp_decode and emits prefill_ring: true.
    ring.allow_ring_prefill_dp_decode = true;
    ReplicaRouter ring_on(2, options(ring));
    ring_on.confirm_ownership(0, false, 1);
    require(ring_on.place(long_job, states) < 2, "ring_on placement failed");
    const auto ring_last = ring_on.cluster_counters().last;
    require(ring_last.mode == Mode::local_single && ring_last.prefill_ring &&
            ring_last.reason == "ring_prefill_dp_decode",
            "split pair did not reach ring_prefill_dp_decode");
    const auto ring_counters_json = ring_on.cluster_counters().json();
    const auto* ring_json_flag = ring_counters_json.find("last")->find("prefill_ring");
    require(ring_json_flag && ring_json_flag->as_bool(),
            "router cluster_counters JSON omitted prefill_ring");

    // Respects rejoin_dwell_ms after a confirmed split.
    ring.rejoin_dwell_ms = 60000;
    ReplicaRouter ring_dwell(2, options(ring));
    ring_dwell.confirm_ownership(0, false, 1);
    require(ring_dwell.place(long_job, states) < 2, "ring_dwell placement failed");
    require(ring_dwell.cluster_counters().last.mode == Mode::local_single &&
            !ring_dwell.cluster_counters().last.prefill_ring,
            "ring prefill bypassed rejoin_dwell_ms");
}

void burst_crossover() {
    using namespace std::chrono_literals;
    auto states = workers(true);
    auto p = policy();
    p.curve.lockstep_ms = {7, 11, 13, 9};  // losing to DP at 2 and 3, winning at 4
    p.arrival_gather_ms = 1;
    const auto request = job(100, 256);
    ReplicaRouter router(2, options(p));
    for (std::uint64_t c = 1; c <= 4; ++c) {
        AdmissionDrain turn{0, 0, 5 - c};
        require(router.place(request, states, 0, &turn) == 0, "queued pair was split too early");
        const auto choice = router.cluster_counters().last;
        require(choice.mode == Mode::lockstep_pair && choice.requests == c && choice.priced_width == 4,
                "queued requests double counted or wrong crossover");
    }
    require(router.cluster_counters().changes == 0 && router.inflight(0) == 4 && !router.inflight(1),
            "lookahead altered reservations or thrashed");
    const auto first_choice = [&](const RouteRequest& incoming) {
        ReplicaRouter fresh(2, options(p));
        AdmissionDrain turn{0, 0, 4};
        require(fresh.place(incoming, states, 0, &turn) < 2, "lost local fallback");
        return fresh.cluster_counters().last;
    };
    require(first_choice(job(100, 2)).mode == Mode::replicated_dp, "ignored parallel prefill opportunity");
    states[1].capacity.slots_total = 3;
    require(first_choice(request).mode == Mode::replicated_dp, "projected beyond peer slot capacity");
    states[1].capacity.slots_total = 8;
    states[0].capacity.kv_bytes_free = states[1].capacity.kv_bytes_free = 3;
    auto heavy = request;
    heavy.kv_bytes_required = 1;
    require(first_choice(heavy).mode == Mode::replicated_dp, "projected beyond KV credit");
    for (const auto invalid : {0.0, 12.0}) {
        p.curve.lockstep_ms[1] = invalid;
        require(first_choice(request).reason == "unqualified_ramp", "admitted through unqualified width");
    }
    AdmissionQueue queue;
    const auto cancelled = queue.wait(100, 4, 1s, [] { return AdmissionQueue::Try::placed; },
        [] { return true; }, 1ms, {356, 1ms});
    require(cancelled == AdmissionQueue::Result::cancelled && !queue.queued(), "cancelled gather leaked");
}

void affinity() {
    auto states = workers();
    ReplicaRouter router(2, options());
    const std::string prefix(256, 'x');
    auto hot = job(8192, 1);
    hot.prompt_bytes = prefix;
    const auto first = router.place(hot, states);
    router.first_token(first, hot);
    require(router.place(hot, states) == first && router.last_reason() == RouteReason::prefix, "valuable prefix lost");
    router.first_token(first, hot);
    auto weak = job(10, 1024);
    weak.prompt_bytes = prefix;
    const auto idle = 1U - first;
    require(router.place(weak, states) == idle, "small hint piled onto busy worker");
    router.bind_session("pinned", first);
    weak.session_key = "pinned";
    require(router.place(weak, states) == first && router.last_reason() == RouteReason::session, "session moved");

    // At C1 a credible local prefix can be worth more than a faster joint gap.
    states = workers(true);
    ReplicaRouter paired(2, options());
    require(paired.place(hot, states) == 0, "warm joint leader");
    paired.finished(0, hot);
    require(paired.place(hot, states) == 0 && paired.cluster_counters().last.mode == Mode::local_single,
            "pair ignored prefix cost");
}

void session_prefix_pricing() {
    auto p = policy();
    auto states = workers();
    ReplicaRouter router(2, options(p));
    const std::string history(256, 'h');
    auto turn1 = job(8192, 32);
    turn1.session_key = "sess-long";
    turn1.prompt_bytes = history;
    turn1.full_prompt = true;
    const auto holder = router.place(turn1, states);
    require(holder < 2, "initial session placement");
    router.first_token(holder, turn1);
    router.finished(holder, turn1, {true});

    // Make both workers busy with an active decoding lane (spare slots remain).
    const auto decode = job(100, 32);
    for (unsigned r = 0; r < 2; ++r) {
        const auto placed = router.place(decode, states);
        require(placed < 2, "busy decode placement");
        router.first_token(placed, decode);
    }
    require(router.inflight(holder) == 1, "holder not busy");

    // Follow-up on the same session with a cached long history and prefix_credit > 0 must be priced
    // with its matched prefix fraction rather than treated as a cold prompt that triggers deferral.
    const std::string followup_prompt = history + "tail";
    auto followup = job(8192, 32);
    followup.session_key = "sess-long";
    followup.prompt_bytes = followup_prompt;
    followup.full_prompt = true;
    AdmissionDrain drain;
    require(router.place(followup, states, 0, &drain) == holder && router.last_reason() == RouteReason::session,
            "cached session follow-up refused on busy holder");
    require(drain.requested == 0 && router.cluster_counters().prefill_deferrals == 0,
            "cached session follow-up triggered drain/deferral");
    const auto last = router.cluster_counters().last;
    require(last.prefix_saved_ms > 0 && last.uncached_tokens < p.long_prefill_tokens &&
            std::isfinite(last.marginal_ms), "session hit priced as cold prompt");
    router.finished(holder, followup);

    // A delta request (/v1/sessions/* with full_prompt == false) must NOT earn prefix credit from
    // matching bytes and must still be deferred on a busy holder.
    auto delta = followup;
    delta.full_prompt = false;
    require(router.place(delta, states, 0, &drain) == kNoReplica && router.last_reason() == RouteReason::saturated &&
            drain.requested == (1ULL << holder) && router.cluster_counters().prefill_deferrals == 1,
            "delta session follow-up earned false prefix credit");

    // An unmatched long prompt on the same busy session holder is still deferred.
    const std::string cold_prompt(256, 'z');
    auto cold = job(8192, 32);
    cold.session_key = "sess-long";
    cold.prompt_bytes = cold_prompt;
    cold.full_prompt = true;
    require(router.place(cold, states, 0, &drain) == kNoReplica && router.last_reason() == RouteReason::saturated &&
            drain.requested == (1ULL << holder) && router.cluster_counters().prefill_deferrals == 2,
            "cold session follow-up bypassed unprotected prefill deferral");

    // With prefix_credit == 0, even a matching session prefix gets no credit and is deferred on a busy holder.
    auto no_credit = policy();
    no_credit.prefix_credit = 0;
    ReplicaRouter uncredited(2, options(no_credit));
    const auto h0 = uncredited.place(turn1, states);
    uncredited.finished(h0, turn1);
    for (unsigned r = 0; r < 2; ++r) {
        const auto placed = uncredited.place(decode, states);
        uncredited.first_token(placed, decode);
    }
    require(uncredited.place(followup, states, 0, &drain) == kNoReplica && drain.requested == (1ULL << h0),
            "zero prefix_credit granted session prefix savings");

    // Joint/split decisions at C1 also observe session prefix savings.
    auto paired_states = workers(true);
    ReplicaRouter paired(2, options(p));
    require(paired.place(turn1, paired_states) == 0, "warm paired session leader");
    paired.finished(0, turn1);
    require(paired.place(followup, paired_states) == 0 && paired.last_reason() == RouteReason::session &&
            paired.cluster_counters().last.mode == Mode::local_single &&
            paired.cluster_counters().last.prefix_saved_ms > 0,
            "paired decision ignored session prefix savings");

    // Without a cluster policy, session placement is unchanged.
    ReplicaRouterOptions plain;
    plain.work = WorkPolicy::priced;
    plain.slot_cap = plain.idle_peer_guard = true;
    plain.block_bytes = 16;
    ReplicaRouter no_policy(2, plain);
    const auto np_holder = no_policy.place(turn1, states);
    no_policy.finished(np_holder, turn1);
    for (unsigned r = 0; r < 2; ++r) {
        const auto placed = no_policy.place(decode, states);
        no_policy.first_token(placed, decode);
    }
    require(no_policy.place(followup, states, 0, &drain) == np_holder &&
            no_policy.last_reason() == RouteReason::session && drain.requested == 0,
            "no-policy session placement changed");
}

void protect_decode() {
    using namespace std::chrono_literals;
    const auto decode = job();
    const auto long_job = job(32768);
    auto states = workers();
    states[0].phase_prompt_rows = 32768;
    ReplicaRouter router(2, options());
    for (unsigned r = 0; r < 2; ++r) {
        require(router.place(decode, states) == r, "initial spread");
        router.first_token(r, decode);
    }
    // Both have spare slots. A FAST-only mix cannot protect this exact route.
    AdmissionDrain turn;
    require(router.place(long_job, states, 0, &turn) == kNoReplica && router.last_reason() == RouteReason::saturated &&
            turn.requested && router.cluster_counters().prefill_deferrals == 1, "long prompt blocked active decode");
    const auto target = turn.requested == 1 ? 0U : 1U;
    AdmissionDrain later{turn.requested};
    require(router.place(decode, states, 0, &later) == 1U - target, "drain stole both workers");
    router.finished(target, decode, {true});
    require(router.place(long_job, states, 0, &turn) == target && !turn.requested, "idle worker still blocked");

    auto p = policy();
    p.tier = strix::profile::Name::fast;
    ReplicaRouter mixed(2, options(p));
    for (unsigned r = 0; r < 2; ++r) {
        require(mixed.place(decode, states) == r, "mixed spread");
        mixed.first_token(r, decode);
    }
    require(mixed.place(job(32769), states, 0, &turn) == kNoReplica && turn.requested,
            "phase-program prompt limit ignored");
    RouteKeyStorage storage;
    const auto completion = [&](std::string suffix) {
        auto r = route_request_from_http("/v1/completions", {}, R"({"prompt":[1,2],"temperature":)" + suffix + "}", storage, true);
        r.prompt_tokens = 32768;
        r.estimated_tokens = 32800;
        return r;
    };
    for (const auto* suffix : {"0.7", "0,\"logprobs\":1", "0,\"response_format\":{}"})
        require(mixed.place(completion(suffix), states) == kNoReplica, "ineligible request bypassed idle guard");
    require(mixed.place(completion("0"), states) == 0 &&
            mixed.cluster_counters().last.mode == Mode::asymmetric_dp_with_prefill_offload, "usable mixed worker lost");

    // A cancelled hold must let a lower priority waiter retry without needing
    // any further completions, polls or explicit wakes.
    AdmissionQueue queue;
    using Result = AdmissionQueue::Result;
    using Try = AdmissionQueue::Try;
    std::promise<void> reserved;
    std::atomic<bool> cancel = false;
    auto holding = std::async(std::launch::async, [&] {
        return queue.wait(100, 8, 3s, [&](std::uint64_t, AdmissionDrain& drain) {
            drain.requested = 1;
            reserved.set_value();
            return Try::saturated;
        }, [&] { return cancel.load(); }, 1ms);
    });
    reserved.get_future().wait();
    unsigned tries = 0;
    const auto result = queue.wait(1000, 8, 3s, [&](std::uint64_t, AdmissionDrain& drain) {
        ++tries;
        if (!drain.reserved) return Try::placed;
        cancel = true;
        return Try::saturated;
    }, [] { return false; });
    require(result == Result::admitted && tries == 2 && holding.get() == Result::cancelled && !queue.queued(),
            "cancelled guard stayed in queue");
}

void simulation() {
    using namespace std::chrono_literals;
    enum Event { done, token, arrive };
    using Item = std::tuple<unsigned, Event, unsigned>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> events;
    auto states = workers();
    for (auto& s : states) s.capacity.slots_total = 1;
    ReplicaRouter router(2, options());
    AdmissionQueue queue(8);
    struct Job {
        unsigned arrival;
        RouteRequest route;
        std::size_t owner = kNoReplica;
    };
    std::vector<Job> jobs;
    std::vector<unsigned> pending;
    // Two steady decoders, a long prompt, then short bursts which would
    // indefinitely overtake it without the queue's bounded head start.
    auto add = [&](unsigned arrival, unsigned rows) {
        events.emplace(arrival, arrive, static_cast<unsigned>(jobs.size()));
        jobs.push_back({arrival, job(rows, 1)});
    };
    add(0, 10);
    add(0, 10);
    add(1, 32768);
    for (unsigned t = 2; t < 680; t += 11) { add(t, 10); add(t, 10); }
    unsigned completed = 0, long_wait = 0;
    while (!events.empty()) {
        const auto [now, event, index] = events.top();
        events.pop();
        auto& j = jobs[index];
        if (event == arrive) pending.push_back(index);
        else if (event == token) router.first_token(j.owner, j.route);
        else { router.finished(j.owner, j.route, {true}); ++completed; }
        const auto key = [&](unsigned i) { return queue.priority(jobs[i].route.prompt_tokens, jobs[i].arrival, 1000ms); };
        while (!pending.empty()) {
            const auto best = std::min_element(pending.begin(), pending.end(), [&](auto a, auto b) { return key(a) < key(b); });
            auto& chosen = jobs[*best];
            chosen.owner = router.place(chosen.route, states);
            if (chosen.owner == kNoReplica) {
                require(router.last_reason() == RouteReason::saturated, "eligible waiter refused");
                break;
            }
            require(now - chosen.arrival < 1000, "starved");
            if (*best == 2) long_wait = now - chosen.arrival;
            const auto ttft = static_cast<unsigned>(chosen.route.prompt_tokens / 10U);
            events.emplace(now + ttft, token, *best);
            events.emplace(now + ttft + 10, done, *best);
            pending.erase(best);
        }
    }
    require(long_wait >= 500 && long_wait <= 522 && completed == jobs.size(), "long prompt starvation");
    for (unsigned r = 0; r < 2; ++r)
        require(!router.inflight(r) && !router.prefill_tokens_inflight(r), "work leak");
}
} // namespace

int main() try {
    projection();
    physical_inputs();
    split_prices();
    decisions();
    prompt_counts();
    placement();
    ownership_sweep();
    burst_crossover();
    affinity();
    session_prefix_pricing();
    protect_decode();
    simulation();
    std::cout << "adaptive cluster tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
