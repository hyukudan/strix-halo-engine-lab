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

void pressure_prices() {
    auto p = policy();
    ClusterDemand d{8, false, false, false, true, true};
    d.decode_busy_mask = 3;
    const auto keep = choose_cluster_mode(p, d);
    require(keep.mode == Mode::replicated_dp && keep.reason == "keep_decode_faster" &&
            !keep.prefill_mask && !keep.decode_mask, "offload displaced faster split decode");
    near(keep.dp_tokens_s, 500);
    p.curve.local_ms.back() = 14;
    const auto win = choose_cluster_mode(p, d);
    require(win.mode == Mode::asymmetric_dp_with_prefill_offload && win.reason == "offload_preserves_decode" &&
            win.decode_mask == 1 && win.prefill_mask == 2, "faster full cohort not priced");
    d.local_limits = {4, 4};
    require(choose_cluster_mode(p, d).reason == "offload_capacity", "offload exceeded decode slots");
    d.local_limits = {8, 8};
    p.curve.local_ms.pop_back();
    const auto fallback = choose_cluster_mode(p, d);
    require(fallback.mode == Mode::asymmetric_dp_with_prefill_offload && fallback.reason == "unpriced_offload",
            "missing full cohort extrapolated");

    p = policy();
    p.curve.lockstep_ms.clear();
    p.allow_ring_prefill_dp_decode = true;
    const auto warnings = cluster_price_warnings(p);
    require(warnings.size() == 2 && warnings[0].starts_with("unpriced_width") &&
            warnings[1].starts_with("unpriced_long_prefill"), "startup price warnings missing");
    d = {1, true, true, false, true};
    d.prompt_tokens = p.long_prefill_tokens;
    require(choose_cluster_mode(p, d).reason == "unpriced_width", "missing TP price hidden");
    p.curve.tp_cliques = {{3, {7}}};
    require(choose_cluster_mode(p, d).reason == "unpriced_long_prefill", "missing ring price hidden");
    p.curve.ring_curves = {{2, 2, 2048, 100}};
    require(cluster_price_warnings(p).empty(), "measured clique and ring warned");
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
            mixed.cluster_counters().last.reason == "keep_decode_faster", "usable mixed worker lost");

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

void heterogeneous_n_node_projection() {
    // 1. 2x Strix Halo 128G + 1x 64G with USB4 on {0,1} and TCP to node 2.
    strix::pair::partition::Spec model{};
    model.layers = 32;
    model.resident_bytes = 40e9; // fits all 3 locally, 64G has lower bandwidth & fewer KV slots
    strix::pair::partition::Cluster cluster;
    cluster.rates = {256e6, 256e6, 160e6}; // bytes/ms (256 GB/s, 256 GB/s, 160 GB/s)
    cluster.memory_bytes = {128e9, 128e9, 64e9};
    cluster.link = {0.40, 1.25e6}; // TCP default: 400 us latency, 1.25 GB/s
    ClusterRoofline shape;
    shape.base.fixed_ms = 0.5;
    shape.base.split_bytes = 2560e6; // 2.56 GB read/step -> ~10.5 ms on 256 GB/s, ~16.5 ms on 160 GB/s
    shape.base.replicated_bytes = 0;
    shape.base.trips.assign(16, {64e3}); // 16 trips x 64 KB
    shape.replicated_lane_bytes = 1000e6; // per-lane KV/replicated work so DP(N) beats TP(N) at C >= N
    shape.pairwise_links = {{0, 1, {0.04, 4.0e6}}}; // USB4 between Strix Halo pair: 40 us, 4 GB/s

    auto p = policy();
    p.curve = project_cluster_curve(model, cluster, shape, 8);
    validate_cluster_policy(p);
    require(p.curve.worker_local_ms.size() == 3, "expected 3 per-worker curves");
    near(p.curve.worker_local_ms[0][0], p.curve.worker_local_ms[1][0]);
    require(p.curve.worker_local_ms[0][0] < p.curve.worker_local_ms[2][0], "64G node slower than 128G nodes");
    near(p.curve.local_ms[0], p.curve.worker_local_ms[0][0]);
    require(p.curve.tp_cliques.size() == 4, "3 nodes produce 4 cliques of size >= 2");

    // JSON round-trip preserves worker_local_ms and tp_cliques.
    const auto roundtrip_json = cluster_policy_json(p);
    require(roundtrip_json.find("worker_local_ms") && roundtrip_json.find("tp_cliques"),
            "N-node JSON omitted per-worker curves or cliques");
    const auto reparsed = parse_cluster_policy(parse_json_unique(roundtrip_json.dump()));
    require(cluster_policy_json(reparsed).dump() == roundtrip_json.dump(), "N-node policy JSON round trip");

    // At C=1, USB4 pair {0,1} beats TCP triple {0,1,2} and beats SINGLE_LOCAL(0).
    ClusterDemand d1{1, true, true, false, true};
    d1.local_limits = {8, 8, 2};
    const auto c1 = choose_cluster_mode(p, d1);
    require(c1.mode == Mode::lockstep_pair && c1.tp_mask == 0b011ULL && c1.tp_size == 2U,
            "USB4 pair {0,1} should beat TCP triple {0,1,2} at C=1");
    require(c1.fastest_single == 0U, "fastest single node is 0");

    // When all 3 nodes share fast USB4 links (homogeneous N=3), monotonic TP(3) beats TP(2) beats SINGLE_LOCAL.
    auto homo3_cluster = cluster;
    homo3_cluster.rates = {256e6, 256e6, 256e6};
    homo3_cluster.memory_bytes = {128e9, 128e9, 128e9};
    homo3_cluster.link = {0.03, 4.0e6};
    auto homo3_shape = shape;
    homo3_shape.pairwise_links.clear();
    auto p3 = policy();
    p3.curve = project_cluster_curve(model, homo3_cluster, homo3_shape, 8);
    validate_cluster_policy(p3);
    const auto c1_tp3 = choose_cluster_mode(p3, {1, true, true, false, true});
    require(c1_tp3.mode == Mode::lockstep_pair && c1_tp3.tp_mask == 0b111ULL && c1_tp3.tp_size == 3U,
            "homogeneous 3x USB4 should pick TP(3) at C=1");
    // Compare TP(3) < TP(2) < SINGLE_LOCAL monotonically at C=1.
    double tp2_ms = 0, tp3_ms = 0;
    for (const auto& cl : p3.curve.tp_cliques) {
        if (cl.member_mask == 0b011ULL) tp2_ms = cl.step_ms[0];
        if (cl.member_mask == 0b111ULL) tp3_ms = cl.step_ms[0];
    }
    require(tp3_ms > 0 && tp2_ms > 0 && tp3_ms < tp2_ms && tp2_ms < p3.curve.local_ms[0],
            "monotonic TP(3) < TP(2) < SINGLE_LOCAL violated");
    // At C=3, DP(3) beats TP(3).
    const auto c3_dp = choose_cluster_mode(p3, {3, true, true, false, true});
    require(c3_dp.mode == Mode::replicated_dp && c3_dp.dp_active_mask == 0b111ULL &&
            c3_dp.dp_lanes[0] == 1 && c3_dp.dp_lanes[1] == 1 && c3_dp.dp_lanes[2] == 1,
            "DP(3) should beat TP(3) at C=3 with 1 lane per node");

    // 2. Large 80 GB model on 2x 128G + 1x 64G: 64G cannot run local whole-model, but joins TP(3) via capped share.
    auto large_model = model;
    large_model.resident_bytes = 80e9;
    auto large_cluster = cluster;
    large_cluster.link = {0.03, 4.0e6}; // uniform fast link
    auto large_shape = shape;
    large_shape.replicated_lane_bytes = 128e6; // small C=1 KV read so TP(3) beats TP(2)
    large_shape.pairwise_links.clear();
    auto p_large = policy();
    p_large.curve = project_cluster_curve(large_model, large_cluster, large_shape, 4);
    validate_cluster_policy(p_large);
    require(!p_large.curve.worker_local_ms[0].empty() && !p_large.curve.worker_local_ms[1].empty() &&
            p_large.curve.worker_local_ms[2].empty(),
            "64G node must have empty local curve for 80G model");
    const auto c1_large = choose_cluster_mode(p_large, {1, true, true, false, true});
    require(c1_large.mode == Mode::lockstep_pair && c1_large.tp_mask == 0b111ULL && c1_large.tp_size == 3U,
            "64G node should participate in TP(3) with memory-capped share");
    const auto c4_large = choose_cluster_mode(p_large, {4, false, false, false, true});
    require(c4_large.mode == Mode::replicated_dp && c4_large.dp_lanes[2] == 0 &&
            c4_large.dp_lanes[0] + c4_large.dp_lanes[1] == 4,
            "DP must never assign local lanes to 64G node that cannot hold whole model");

    // 3. Homogeneous & heterogeneous N=4 and scalability check up to N=64.
    strix::pair::partition::Cluster cluster4;
    cluster4.rates = {256e6, 256e6, 160e6, 128e6};
    cluster4.memory_bytes = {128e9, 128e9, 64e9, 64e9};
    cluster4.link = {0.03, 4.0e6};
    auto p4 = policy();
    p4.curve = project_cluster_curve(model, cluster4, homo3_shape, 8);
    validate_cluster_policy(p4);
    require(p4.curve.worker_local_ms.size() == 4 && p4.curve.tp_cliques.size() == 11,
            "N=4 projection curves and cliques");
    ClusterDemand d4{6, true, true, false, true};
    d4.local_limits = {8, 8, 2, 2};
    const auto dec4 = choose_cluster_mode(p4, d4);
    require(dec4.mode == Mode::replicated_dp &&
            dec4.dp_lanes[0] + dec4.dp_lanes[1] + dec4.dp_lanes[2] + dec4.dp_lanes[3] == 6 &&
            dec4.dp_lanes[0] >= dec4.dp_lanes[3],
            "N=4 heterogeneous greedy DP favors faster workers");

    strix::pair::partition::Cluster cluster64;
    cluster64.rates.assign(64, 256e6);
    cluster64.memory_bytes.assign(64, 128e9);
    for (std::size_t r = 32; r < 64; ++r) {
        cluster64.rates[r] = 160e6;
        cluster64.memory_bytes[r] = 64e9;
    }
    cluster64.link = {0.05, 4.0e6};
    auto shape64 = homo3_shape;
    shape64.pairwise_links = {{0, 63, {0.02, 8.0e6}}}; // exercises bit 63 in member_mask
    auto p64 = policy();
    p64.curve = project_cluster_curve(model, cluster64, shape64, 4);
    validate_cluster_policy(p64);
    require(p64.curve.worker_local_ms.size() == 64 && !p64.curve.tp_cliques.empty(),
            "N=64 heterogeneous projection scales cleanly");
    const std::uint64_t bit63_pair = (1ULL << 0) | (1ULL << 63);
    bool found_all64 = false, found_bit63_pair = false;
    for (const auto& cl : p64.curve.tp_cliques) {
        if (cl.member_mask == ~std::uint64_t{0}) found_all64 = true;
        if (cl.member_mask == bit63_pair) found_bit63_pair = true;
    }
    require(found_all64 && found_bit63_pair, "N=64 cliques must include bit 63 masks (~0ULL and {0,63})");
    // JSON round-trip preserves uint64_t member_mask with bit 63 set.
    {
        const auto j64 = cluster_policy_json(p64);
        const auto parsed64 = parse_cluster_policy(parse_json_unique(j64.dump()));
        require(cluster_policy_json(parsed64).dump() == j64.dump(), "N=64 JSON round trip");
        bool rt_all64 = false, rt_pair63 = false;
        for (const auto& cl : parsed64.curve.tp_cliques) {
            if (cl.member_mask == ~std::uint64_t{0}) rt_all64 = true;
            if (cl.member_mask == bit63_pair) rt_pair63 = true;
        }
        require(rt_all64 && rt_pair63, "JSON round trip corrupted bit 63 in member_mask");
    }
    ClusterDemand d64{64, true, true, false, true};
    d64.local_limits = std::vector<std::uint64_t>(64, 4);
    const auto dec64 = choose_cluster_mode(p64, d64);
    require(dec64.mode == Mode::replicated_dp && dec64.dp_lanes[0] >= dec64.dp_lanes[63] &&
            dec64.dp_lanes[0] > 0,
            "N=64 heterogeneous greedy DP favors faster workers");

    // 4. Discrete split_units quantization preserved under memory-cap clamp (P3-2).
    {
        strix::pair::partition::Spec m_cap{};
        m_cap.layers = 1;
        m_cap.resident_bytes = 100.0;
        strix::pair::partition::Cluster c_cap;
        c_cap.rates = {200.0, 100.0};
        c_cap.memory_bytes = {60.0, 100.0}; // rank 0 capped at 0.60 => floor(0.60*8) = 4 units (0.50), rank 1 gets 4 units (0.50)
        c_cap.link = {0.0, 0.0};
        ClusterRoofline r_cap;
        r_cap.base.split_bytes = 1000.0;
        r_cap.split_units = 8;
        const auto quantized = project_cluster_curve(m_cap, c_cap, r_cap, 1);
        require(quantized.tp_cliques.size() == 1, "quantized memory-capped clique missing");
        // Quantized shares {0.5, 0.5}: max(500/200, 500/100) = 5.0 ms (continuous {0.6, 0.4} would be 4.0 ms).
        near(quantized.tp_cliques.front().step_ms[0], 5.0);

        // When discrete unit caps sum to < split_units (floor(0.45*8)=3 each => 6 < 8), clique is infeasible.
        c_cap.memory_bytes = {45.0, 45.0};
        const auto infeasible = project_cluster_curve(m_cap, c_cap, r_cap, 1);
        require(infeasible.tp_cliques.empty(), "infeasible discrete split_units cap admitted");
    }
}

void n_node_decisions_and_hybrid_pd() {
    // Greedy convex assignment on heterogeneous 3-node cluster: 2x fast (10,12,14,16) + 1x slow (18,22,26,30).
    auto p = policy();
    p.curve.worker_local_ms = {
        {10, 12, 14, 16},
        {10, 12, 14, 16},
        {18, 22, 26, 30},
    };
    p.curve.local_ms = {10, 12, 14, 16};
    p.curve.lockstep_ms = {6, 11, 13, 16};
    p.curve.tp_cliques = {
        {0b011ULL, {6.5, 11, 13, 16}},
        {0b111ULL, {9.5, 13, 15, 18}}, // slow link/node makes TP(3) slower than TP(2)
    };
    validate_cluster_policy(p);

    // C=1 with only slow clique {0,1,2} vs fast single worker: when worker 2 is fastest single (no TP win).
    {
        auto pf = p;
        pf.curve.worker_local_ms = {{18, 22, 26, 30}, {18, 22, 26, 30}, {8, 10, 12, 14}};
        pf.curve.local_ms = {8, 10, 12, 14};
        pf.curve.tp_cliques = {{0b011ULL, {11, 15, 19, 23}}, {0b111ULL, {8.2, 11, 14, 17}}};
        const auto single_wins = choose_cluster_mode(pf, {1, true, true, false, true});
        require(single_wins.mode == Mode::local_single && single_wins.fastest_single == 2U &&
                single_wins.reason == "one_worker_faster",
                "SINGLE_LOCAL(r_fast=2) must beat slower TP(K) cliques");
    }

    // Greedy DP progression on 2x fast + 1x slow:
    // C=2 -> [1,1,0], C=3 -> [2,1,0] (fast marginal +66.7 > slow +55.6), C=5 -> [2,2,1].
    for (const auto& [c, e0, e1, e2] : std::array<std::tuple<std::uint64_t, std::uint32_t, std::uint32_t, std::uint32_t>, 3>{
             {{2, 1, 1, 0}, {3, 2, 1, 0}, {5, 2, 2, 1}}}) {
        ClusterDemand d{c, false, false, false, true};
        d.local_limits = {4, 4, 4};
        const auto dec = choose_cluster_mode(p, d);
        require(dec.mode == Mode::replicated_dp &&
                dec.dp_lanes[0] == e0 && dec.dp_lanes[1] == e1 && dec.dp_lanes[2] == e2,
                "greedy convex DP assignment mismatch on 3 heterogeneous workers");
    }

    // HYBRID_PD(D_mask, P_mask) hints under prefill pressure.
    ClusterDemand pd{3, true, true, false, true, true}; // prefill_pressure = true
    pd.local_limits = {4, 4, 4};
    pd.decode_busy_mask = 0b011ULL;    // workers 0 and 1 decoding
    pd.prefill_capable_mask = 0b100ULL; // worker 2 idle for prefill offload
    const auto pd_dec = choose_cluster_mode(p, pd);
    require(pd_dec.mode == Mode::asymmetric_dp_with_prefill_offload &&
            pd_dec.decode_mask == 0b011ULL && pd_dec.prefill_mask == 0b100ULL,
            "HYBRID_PD did not preserve busy decode mask and idle prefill mask");
    ClusterCounters counters;
    counters.record(pd_dec);
    const auto cj = counters.json();
    require(cj.find("last")->find("decode_mask")->as_int() == 0b011 &&
            cj.find("last")->find("prefill_mask")->as_int() == 0b100,
            "ClusterCounters JSON omitted HYBRID_PD masks");

    // When no busy mask is supplied, explicit worker_prefill_ms_per_ktok routes fastest prefiller to P_mask.
    ClusterDemand pd_speed{4, false, false, false, true, true};
    pd_speed.local_limits = {4, 4, 4};
    pd_speed.worker_prefill_ms_per_ktok = {120.0, 40.0, 110.0}; // worker 1 fastest prefill
    const auto pd_speed_dec = choose_cluster_mode(p, pd_speed);
    require(pd_speed_dec.mode == Mode::asymmetric_dp_with_prefill_offload &&
            pd_speed_dec.prefill_mask == 0b010ULL && pd_speed_dec.decode_mask == 0b101ULL,
            "HYBRID_PD did not select fastest prefill worker for P_mask");

    // HYBRID_PD when decode_busy_mask only contains a non-local-capable worker bit (P3-2).
    {
        auto p_nonlocal = p;
        p_nonlocal.curve.worker_local_ms = {{10, 12, 14, 16}, {14, 17, 20, 23}, {}};
        ClusterDemand pd_nl{3, false, false, false, true, true};
        pd_nl.local_limits = {4, 4, 4};
        pd_nl.decode_busy_mask = 0b100ULL; // only non-local worker 2 has bit set
        const auto dec_nl = choose_cluster_mode(p_nonlocal, pd_nl);
        require(dec_nl.mode == Mode::asymmetric_dp_with_prefill_offload &&
                dec_nl.decode_mask != 0 && dec_nl.prefill_mask != 0 &&
                (dec_nl.decode_mask & dec_nl.prefill_mask) == 0 &&
                (dec_nl.decode_mask | dec_nl.prefill_mask) == 0b011ULL,
                "HYBRID_PD failed when decode_busy_mask only set non-local worker bits");
    }
}

void n_node_router_placement() {
    // 3-node heterogeneous cluster: 2x Strix Halo 128G (USB4 pair) + 1x 64G standalone (TCP / slower).
    auto p = policy();
    p.rejoin_dwell_ms = 0;
    p.curve.worker_local_ms = {
        {10, 12, 14, 16, 18, 20, 22, 24},
        {10, 12, 14, 16, 18, 20, 22, 24},
        {16, 20, 24, 28, 32, 36, 40, 44},
    };
    p.curve.local_ms = {10, 12, 14, 16, 18, 20, 22, 24};
    p.curve.lockstep_ms = {6.5, 11, 13, 16, 18, 20, 22, 24};
    p.curve.tp_cliques = {
        {0b011ULL, {6.5, 11, 13, 16, 18, 20, 22, 24}},
        {0b111ULL, {9.8, 14, 16, 19, 21, 23, 25, 27}},
    };

    std::vector<ReplicaState> states(3);
    for (unsigned r = 0; r < 3; ++r) {
        states[r].healthy = true;
        states[r].worker_instance_id = "node-" + std::to_string(r);
        states[r].execution_identity = r < 2 ? "strix-halo-hip-128g" : "strix-halo-hip-64g";
        states[r].capacity.slots_total = r < 2 ? 8 : 2;
        states[r].routed_at_probe = 0;
        if (r < 2) {
            states[r].ownership_epoch = 0;
            states[r].joint = true;
            states[r].cluster = {"usb4-pair", r, 8, strix::profile::Name::standard, true, true};
        }
    }
    require(cluster_members_compatible(p, states), "hybrid USB4 pair + standalone node should be compatible");

    // Verify 3-node single group, per-group execution_identity, global worker_instance_id uniqueness, and invalid rank rejection.
    {
        auto grp3 = states;
        grp3[2].cluster = {"usb4-pair", 2, 8, strix::profile::Name::standard, true, true};
        require(!cluster_members_compatible(p, grp3), "mismatched execution_identity inside group must be rejected");
        grp3[2].execution_identity = grp3[0].execution_identity;
        require(cluster_members_compatible(p, grp3), "3-node single group compatible");
        grp3[2].execution_identity.clear();
        require(!cluster_members_compatible(p, grp3), "empty execution_identity inside group must be rejected");
        grp3[2].execution_identity = grp3[0].execution_identity;
        grp3[2].cluster.rank = 3;
        require(!cluster_members_compatible(p, grp3), "non-contiguous rank must be rejected");
        grp3[2].cluster.rank = 1;
        require(!cluster_members_compatible(p, grp3), "duplicate rank must be rejected");

        // Duplicate worker_instance_id between grouped and standalone worker must be rejected.
        auto dup = states;
        dup[2].worker_instance_id = dup[0].worker_instance_id;
        require(!cluster_members_compatible(p, dup), "duplicate worker_instance_id across group/standalone must be rejected");
    }

    // P1-2: Bound 3-node group must match exact group mask (not a sub-clique excluding rank 0) and dispatch to rank 0.
    {
        std::vector<ReplicaState> grp3(3);
        for (unsigned r = 0; r < 3; ++r) {
            grp3[r].healthy = true;
            grp3[r].worker_instance_id = "g3-" + std::to_string(r);
            grp3[r].execution_identity = "fixture-v1";
            grp3[r].capacity.slots_total = 8;
            grp3[r].routed_at_probe = 0;
            grp3[r].ownership_epoch = 0;
            grp3[r].joint = true;
            // Place rank 0 at replica index 2 to verify leader dispatch uses cluster.rank == 0, not lowest mask bit.
            const std::uint32_t rank = (r + 1U) % 3U;
            grp3[r].cluster = {"tp3-group", rank, 8, strix::profile::Name::standard, true, true};
        }
        auto p_sub = policy();
        p_sub.rejoin_dwell_ms = 0;
        p_sub.curve.worker_local_ms = {{10, 12}, {10, 12}, {10, 12}};
        p_sub.curve.tp_cliques = {
            {0b011ULL, {5.0, 9.0}},  // faster proper sub-clique excluding rank 0 (index 2)
            {0b111ULL, {7.0, 11.0}}, // exact bound group
        };
        ReplicaRouter r_exact(3, options(p_sub));
        const auto sel = r_exact.place(job(100, 64), grp3);
        const auto d_exact = r_exact.cluster_counters().last;
        require(sel == 2U && d_exact.mode == Mode::lockstep_pair && d_exact.tp_mask == 0b111ULL &&
                d_exact.tp_size == 3U,
                "bound 3-node group must match exact 0b111 clique and dispatch to rank-0 leader at index 2");

        // If exact group clique is absent (only sub-clique 0b011 present), must NOT run lockstep on a sub-clique.
        auto p_missing = p_sub;
        p_missing.curve.tp_cliques = {{0b011ULL, {5.0, 9.0}}};
        ReplicaRouter r_missing(3, options(p_missing));
        const auto sel2 = r_missing.place(job(100, 64), grp3);
        require(sel2 < 3U && r_missing.cluster_counters().last.mode == Mode::local_single,
                "bound 3-node group without exact clique must stay local_single");
    }

    // P2-3: Permanently non-local node (empty worker_local_ms) must never be misclassified as saturated/prefill_deferrals.
    {
        auto p_nl = policy();
        p_nl.curve.worker_local_ms = {{10, 12}, {10, 12}, {}};
        auto nl_states = states;
        nl_states[0].healthy = false;
        nl_states[1].healthy = false;
        nl_states[2].cluster = {};
        auto nl_opts = options(p_nl);
        nl_opts.allow_heterogeneous = true;
        ReplicaRouter r_nl(3, nl_opts);
        require(r_nl.place(job(100, 64), nl_states) == kNoReplica &&
                r_nl.last_reason() == RouteReason::none &&
                r_nl.cluster_counters().prefill_deferrals == 0,
                "non-local node must not trigger RouteReason::saturated or prefill_deferrals");
    }

    // P2-3: Mid-transition group in partial-cluster topology must be excluded from local dispatch.
    {
        auto trans_states = states;
        trans_states[0].ownership_epoch = 1;
        trans_states[1].ownership_epoch = 2; // group {0,1} mid-transition (!consistent)
        auto trans_opts = options(p);
        trans_opts.allow_heterogeneous = true;
        ReplicaRouter r_trans(3, trans_opts);
        const auto sel = r_trans.place(job(100, 64), trans_states);
        require(sel == 2U, "mid-transition group {0,1} must be excluded in favor of standalone node 2");
        r_trans.finished(sel, job(100, 64));
    }

    // P2-1 & P3-1: 4-node dual-pair compatibility & routing ({0,1} + {2,3}).
    {
        std::vector<ReplicaState> dual(4);
        for (unsigned r = 0; r < 4; ++r) {
            dual[r].healthy = true;
            dual[r].worker_instance_id = "dual-" + std::to_string(r);
            dual[r].execution_identity = r < 2 ? "hip-pair-a" : "hip-pair-b";
            dual[r].capacity.slots_total = 4;
            dual[r].routed_at_probe = 0;
            dual[r].ownership_epoch = 0;
            dual[r].joint = true;
            // pair-a: {0(rank 0), 1(rank 1)}; pair-b: {2(rank 1), 3(rank 0)} to also test non-zero leader index.
            const std::uint32_t rank = r < 2 ? r : (3U - r);
            dual[r].cluster = {r < 2 ? "pair-a" : "pair-b", rank, 4, strix::profile::Name::standard, true, true};
        }
        auto p_dual = policy();
        p_dual.rejoin_dwell_ms = 60000;
        p_dual.curve.worker_local_ms = {
            {10, 12, 14, 16},
            {10, 12, 14, 16},
            {10, 12, 14, 16},
            {10, 12, 14, 16},
        };
        p_dual.curve.tp_cliques = {
            {0b0011ULL, {6.5, 11, 13, 16}},
            {0b1100ULL, {5.5, 10, 12, 15}}, // pair-b is faster at C=1
            {0b1111ULL, {4.0, 7, 9, 11}},   // unbound 4-node clique must NOT be selected
        };
        require(cluster_members_compatible(p_dual, dual), "4-node dual-pair should be compatible");
        auto dup_dual = dual;
        dup_dual[2].worker_instance_id = dup_dual[0].worker_instance_id;
        require(!cluster_members_compatible(p_dual, dup_dual),
                "duplicate worker_instance_id across disjoint pairs must be rejected");

        auto dual_opts = options(p_dual);
        dual_opts.allow_heterogeneous = true;
        ReplicaRouter r_dual(4, dual_opts);
        const auto req_d = job(100, 64);

        // C=1 picks faster pair-b {2,3} and dispatches to its rank-0 leader at index 3.
        const auto d1 = r_dual.place(req_d, dual);
        const auto dec1 = r_dual.cluster_counters().last;
        require(d1 == 3U && dec1.mode == Mode::lockstep_pair && dec1.tp_mask == 0b1100ULL && dec1.tp_size == 2U,
                "dual-pair C=1 must pick faster pair-b and dispatch to rank-0 leader 3");
        // Verify independent shadow counters on pair-b follower (replica 2).
        dual[3].capacity.slots_busy = 1;
        dual[3].routed_at_probe = 1;
        dual[2].capacity.slots_busy = 1;
        dual[2].capacity.shadow_slots = 1;
        dual[2].capacity.shadow_epoch = 0;
        r_dual.first_token(3, req_d);
        const auto d2 = r_dual.place(req_d, dual);
        require(d2 < 4U && r_dual.cluster_counters().last.requests == 2U,
                "dual-pair follower shadow slot must not be double-counted");
        r_dual.finished(d2, req_d);
        r_dual.finished(3, req_d, {true});
        dual[3].capacity.slots_busy = 0;
        dual[3].routed_at_probe = 0;
        dual[2].capacity.slots_busy = 0;
        dual[2].capacity.shadow_slots = 0;

        // Per-group ownership: splitting pair-b with 60s dwell does NOT prevent pair-a from running lockstep!
        r_dual.confirm_ownership(3, false, 1);
        const auto d3 = r_dual.place(req_d, dual);
        const auto dec3 = r_dual.cluster_counters().last;
        require(d3 == 0U && dec3.mode == Mode::lockstep_pair && dec3.tp_mask == 0b0011ULL,
                "split dwell on pair-b must not block healthy idle pair-a from lockstep");
        r_dual.finished(0, req_d);

        // Multi-lane joint cohort on pair-a must NOT block local dispatch onto pair-b!
        auto p_multi = p_dual;
        p_multi.rejoin_dwell_ms = 0;
        p_multi.curve.tp_cliques = {
            {0b0011ULL, {5.0, 5.5, 13, 16}}, // pair-a wins at C=1 and C=2, loses at C=3
            {0b1100ULL, {8.5, 11, 13, 16}},
        };
        auto multi_opts = options(p_multi);
        multi_opts.allow_heterogeneous = true;
        ReplicaRouter r_multi(4, multi_opts);
        require(r_multi.place(req_d, dual) == 0U && r_multi.cluster_counters().last.mode == Mode::lockstep_pair,
                "multi-lane pair-a lane 1");
        r_multi.first_token(0, req_d);
        require(r_multi.place(req_d, dual) == 0U && r_multi.cluster_counters().last.mode == Mode::lockstep_pair,
                "multi-lane pair-a lane 2");
        r_multi.first_token(0, req_d);
        // Lane 3 should place on idle pair-b (leader 3) in lockstep_pair even while pair-a holds 2 joint lanes!
        const auto d_pair_b = r_multi.place(req_d, dual);
        const auto dec_pair_b = r_multi.cluster_counters().last;
        require(d_pair_b == 3U && dec_pair_b.mode == Mode::lockstep_pair &&
                dec_pair_b.tp_mask == 0b1100ULL && dec_pair_b.priced_width == 1U && dec_pair_b.requests == 3U,
                "idle pair-b must enter lockstep_pair while pair-a holds a 2-lane joint cohort");
        r_multi.first_token(3, req_d);
        // Lane 4 splits pair-b onto replica 2 in replicated_dp without being blocked by pair-a's 2-lane joint cohort!
        const auto d_other = r_multi.place(req_d, dual);
        require(d_other == 2U && r_multi.cluster_counters().last.mode == Mode::replicated_dp,
                "multi-lane joint cohort on pair-a must not block local dispatch onto pair-b");
        r_multi.finished(d_other, req_d);
        r_multi.finished(3, req_d, {true});
        r_multi.finished(0, req_d, {true});
        r_multi.finished(0, req_d, {true});
    }

    auto opts = options(p);
    opts.allow_heterogeneous = true;
    ReplicaRouter router(3, opts);

    // C=1 selects USB4 TP(2) clique {0,1} and dispatches on leader 0.
    const auto req = job(100, 64);
    require(router.place(req, states) == 0U, "C=1 should dispatch on USB4 clique leader 0");
    auto last = router.cluster_counters().last;
    require(last.mode == Mode::lockstep_pair && last.tp_mask == 0b011ULL && last.tp_size == 2U,
            "router should select USB4 TP(2) clique {0,1}");
    router.first_token(0, req);

    // C=2 splits to replicated_dp onto fast idle worker 1 (faster than 64G worker 2).
    const auto r2 = router.place(req, states);
    require(r2 == 1U && router.cluster_counters().last.mode == Mode::replicated_dp,
            "C=2 should place on second fast 128G worker in DP");
    router.confirm_ownership(0, false, 1);
    router.first_token(1, req);

    // Long prompt while workers 0 and 1 are decoding offloads to idle worker 2 with HYBRID_PD hint!
    const auto long_req = job(8192, 32);
    const auto r3 = router.place(long_req, states);
    last = router.cluster_counters().last;
    require(r3 == 2U && last.mode == Mode::asymmetric_dp_with_prefill_offload &&
            last.decode_mask == 0b011ULL && last.prefill_mask == 0b100ULL,
            "long prompt should offload to idle 64G worker with HYBRID_PD(D=0b011, P=0b100)");

    router.finished(2, long_req);
    router.finished(1, req, {true});
    router.finished(0, req, {true});

    // 4-node independent heterogeneous router with allow_heterogeneous=true.
    std::vector<ReplicaState> states4(4);
    for (unsigned r = 0; r < 4; ++r) {
        states4[r].healthy = true;
        states4[r].worker_instance_id = "w-" + std::to_string(r);
        states4[r].execution_identity = r < 2 ? "backend-hip" : "backend-cuda";
        states4[r].capacity.slots_total = 4;
        states4[r].routed_at_probe = 0;
    }
    auto p4 = policy();
    p4.curve.worker_local_ms = {
        {10, 12, 14, 16},
        {10, 12, 14, 16},
        {14, 17, 20, 23},
        {14, 17, 20, 23},
    };
    auto opts4 = options(p4);
    opts4.allow_heterogeneous = true;
    ReplicaRouter router4(4, opts4);
    const auto w0 = router4.place(req, states4);
    const auto w1 = router4.place(req, states4);
    require((w0 == 0U && w1 == 1U) || (w0 == 1U && w1 == 0U),
            "4-node heterogeneous router prefers the two faster workers first");
    router4.finished(w0, req);
    router4.finished(w1, req);
}
void router_p2_and_rejoin_tests() {
    const auto req = job(100, 64);

    // Helper: 3-node topology with pair {0,1} + standalone {2}.
    const auto make_pair_plus_standalone = [] {
        std::vector<ReplicaState> st(3);
        for (unsigned r = 0; r < 3; ++r) {
            st[r].healthy = true;
            st[r].worker_instance_id = "p2-node-" + std::to_string(r);
            st[r].execution_identity = "fixture-v1";
            st[r].capacity.slots_total = 4;
            st[r].routed_at_probe = 0;
            if (r < 2) {
                st[r].ownership_epoch = 0;
                st[r].joint = true;
                st[r].cluster = {"pair-01", r, 4, strix::profile::Name::standard, true, true};
            }
        }
        return st;
    };

    // Carbon P2-1: cursor_ == 1 with busy multi-lane joint pair {0,1} + idle standalone {2}.
    {
        auto st = make_pair_plus_standalone();
        auto p = policy();
        p.rejoin_dwell_ms = 0;
        p.curve.worker_local_ms = {
            {10, 12, 14, 16},
            {10, 12, 14, 16},
            {10, 12, 14, 16},
        };
        p.curve.tp_cliques = {
            {0b011ULL, {5.0, 5.5, 13.0, 16.0}}, // wins at C=1,2; loses at C=3
        };
        ReplicaRouter router(3, options(p));
        // Bind a session to leader 0 so lane 2 does not advance cursor_ past 1.
        router.bind_session("keep-cursor-1", 0);
        require(router.place(req, st) == 0U && router.cluster_counters().last.mode == Mode::lockstep_pair,
                "P2-1: lane 1 must enter lockstep_pair on leader 0 (cursor_ -> 1)");
        router.first_token(0, req);
        auto req_s = req;
        req_s.session_key = "keep-cursor-1";
        require(router.place(req_s, st) == 0U && router.cluster_counters().last.mode == Mode::lockstep_pair,
                "P2-1: lane 2 must widen lockstep_pair on leader 0 while keeping cursor_ == 1");
        router.first_token(0, req_s);
        // Lane 3 with cursor_ == 1 must fence {0,1} out of local usable() and place on idle standalone {2}.
        const auto r3 = router.place(req, st);
        require(r3 == 2U && router.cluster_counters().last.mode == Mode::replicated_dp,
                "P2-1: cursor_ == 1 with multi-lane pair {0,1} must route to idle standalone {2}");
        router.finished(r3, req);

        // Even if standalone {2} is slower than {0,1}, multi-lane joint pair {0,1} must stay fenced out of local usable().
        auto p_slow = p;
        p_slow.curve.worker_local_ms[2] = {16, 20, 24, 28};
        ReplicaRouter r_slow(3, options(p_slow));
        require(r_slow.place(req, st) == 0U, "P2-1 slow standalone: lane 1");
        r_slow.first_token(0, req);
        require(r_slow.place(req, st) == 0U, "P2-1 slow standalone: lane 2");
        r_slow.first_token(0, req);
        require(r_slow.place(req, st) == 2U && r_slow.cluster_counters().last.mode == Mode::replicated_dp,
                "P2-1: multi-lane pair {0,1} must fence follower 1 even when standalone {2} is slower");

        // When standalone {2} is full, a multi-lane pair that CANNOT widen returns saturated (waits_for_capacity).
        st[2].capacity.slots_busy = 4;
        AdmissionDrain drain;
        require(router.place(req, st, 0, &drain) == kNoReplica &&
                router.last_reason() == RouteReason::saturated && drain.requested == (1ULL << 0),
                "P2-1: full standalone + non-widening multi-lane pair must return saturated");

        // Keeping slot_and_kv_ready(r) true still lets the multi-lane pair widen in lockstep_pair when C=3 wins,
        // both when standalone {2} is idle and when standalone {2} is full.
        auto p_widen = p;
        p_widen.curve.tp_cliques = {{0b011ULL, {5.0, 5.5, 6.0, 6.5}}};
        ReplicaRouter r_widen(3, options(p_widen));
        auto st_widen = make_pair_plus_standalone();
        require(r_widen.place(req, st_widen) == 0U, "P2-1 widen: lane 1");
        r_widen.first_token(0, req);
        require(r_widen.place(req, st_widen) == 0U, "P2-1 widen: lane 2");
        r_widen.first_token(0, req);
        require(r_widen.place(req, st_widen) == 0U && r_widen.cluster_counters().last.mode == Mode::lockstep_pair,
                "P2-1: multi-lane pair must still widen to lane 3 while standalone is idle");
        r_widen.first_token(0, req);
        st_widen[2].capacity.slots_busy = 4; // standalone full
        require(r_widen.place(req, st_widen) == 0U && r_widen.cluster_counters().last.mode == Mode::lockstep_pair,
                "P2-1: multi-lane pair must still widen to lane 4 even when standalone is full");
    }

    // Carbon P2-2: dead rank 0 in {0,1} fails over cleanly to standalone {2} (and never marks broken follower saturated).
    {
        auto st = make_pair_plus_standalone();
        auto p = policy();
        p.curve.worker_local_ms = {
            {10, 12, 14, 16},
            {10, 12, 14, 16},
            {16, 20, 24, 28}, // slower than follower 1, so follower 1 would win without broken_group_mask
        };
        p.curve.tp_cliques = {{0b011ULL, {6.5, 11.0, 13.0, 16.0}}};
        ReplicaRouter router(3, options(p));

        st[0].healthy = false; // rank 0 dead; rank 1 still healthy
        const auto placed = router.place(req, st);
        require(placed == 2U && router.cluster_counters().last.mode == Mode::local_single,
                "P2-2: dead rank 0 in {0,1} must fail over cleanly to standalone {2}");
        router.finished(placed, req);

        // When standalone {2} is also unhealthy, broken follower 1 must NOT trigger RouteReason::saturated.
        st[2].healthy = false;
        require(router.place(req, st) == kNoReplica && router.last_reason() == RouteReason::none,
                "P2-2: broken group follower must be excluded from waits_for_capacity (RouteReason::none)");

        // When standalone {2} is healthy but full, RouteReason::saturated reflects standalone {2}, not broken {1}.
        st[2].healthy = true;
        st[2].capacity.slots_busy = 4;
        require(router.place(req, st) == kNoReplica && router.last_reason() == RouteReason::saturated,
                "P2-2: full healthy standalone should still mark RouteReason::saturated");
    }

    // Carbon P2-3: group-local load (1 + group_load) & tie-break favoring non-active-joint replicas.
    {
        // (a) 4-node dual-pair: idle pair-b enters lockstep_pair while pair-a is busy.
        std::vector<ReplicaState> dual(4);
        for (unsigned r = 0; r < 4; ++r) {
            dual[r].healthy = true;
            dual[r].worker_instance_id = "p23-dual-" + std::to_string(r);
            dual[r].execution_identity = "fixture-v1";
            dual[r].capacity.slots_total = 4;
            dual[r].routed_at_probe = 0;
            dual[r].ownership_epoch = 0;
            dual[r].joint = true;
            dual[r].cluster = {r < 2 ? "pair-a" : "pair-b", r % 2U, 4, strix::profile::Name::standard, true, true};
        }
        auto p_dual = policy();
        p_dual.rejoin_dwell_ms = 0;
        p_dual.curve.worker_local_ms = {{10, 12, 14, 16}, {10, 12, 14, 16}, {10, 12, 14, 16}, {10, 12, 14, 16}};
        p_dual.curve.tp_cliques = {
            {0b0011ULL, {6.0, 11.0, 13.0, 16.0}}, // pair-a wins at C=1, loses at C=2
            {0b1100ULL, {6.5, 11.0, 13.0, 16.0}}, // pair-b wins at C=1, loses at C=2
        };
        ReplicaRouter r_dual(4, options(p_dual));
        require(r_dual.place(req, dual) == 0U && r_dual.cluster_counters().last.mode == Mode::lockstep_pair &&
                r_dual.cluster_counters().last.tp_mask == 0b0011ULL,
                "P2-3a: req 1 enters lockstep_pair on pair-a");
        r_dual.first_token(0, req);
        const auto d2 = r_dual.place(req, dual);
        const auto dec2 = r_dual.cluster_counters().last;
        require(d2 == 2U && dec2.mode == Mode::lockstep_pair && dec2.tp_mask == 0b1100ULL &&
                dec2.priced_width == 1U && dec2.requests == 2U,
                "P2-3a: idle pair-b must enter lockstep_pair while pair-a is busy");

        // (b) 3-node: active 1-lane joint pair {0,1} priced at group-local width 2 while standalone {2} has traffic
        // (fleet-wide width 3 would lose, group-local width 2 wins).
        auto st3 = make_pair_plus_standalone();
        auto p3 = policy();
        p3.rejoin_dwell_ms = 0;
        p3.curve.worker_local_ms = {{10, 12, 14, 16}, {10, 12, 14, 16}, {10, 12, 14, 16}};
        p3.curve.tp_cliques = {{0b011ULL, {6.0, 7.5, 13.0, 16.0}}}; // wins at width 1 & 2, loses at width 3
        ReplicaRouter r3(3, options(p3));
        require(r3.place(req, st3) == 0U && r3.cluster_counters().last.mode == Mode::lockstep_pair,
                "P2-3b: req 1 enters lockstep_pair on {0,1}");
        r3.first_token(0, req);
        st3[2].capacity.slots_busy = 1; // standalone {2} has active traffic -> fleet demand is 3, group load is 1
        const auto w2 = r3.place(req, st3);
        const auto dec_w2 = r3.cluster_counters().last;
        require(w2 == 0U && dec_w2.mode == Mode::lockstep_pair && dec_w2.priced_width == 2U &&
                dec_w2.requests == 3U,
                "P2-3b: active 1-lane joint group must be priced at width 2, not fleet-wide width 3");

        // (c) Tie-break favors genuinely idle standalone {2} over follower {1} of active joint pair {0,1}
        // even when cursor_ == 1 and local costs/loads are equal.
        auto st_tie = make_pair_plus_standalone();
        auto p_tie = policy();
        p_tie.rejoin_dwell_ms = 0;
        p_tie.curve.worker_local_ms = {{10, 12, 14, 16}, {10, 12, 14, 16}, {10, 12, 14, 16}};
        p_tie.curve.tp_cliques = {{0b011ULL, {6.5, 11.0, 13.0, 16.0}}}; // wins at C=1, loses at C=2
        ReplicaRouter r_tie(3, options(p_tie));
        require(r_tie.place(req, st_tie) == 0U && r_tie.cluster_counters().last.mode == Mode::lockstep_pair,
                "P2-3c: req 1 enters lockstep_pair on {0,1} (cursor_ -> 1)");
        r_tie.first_token(0, req);
        const auto t2 = r_tie.place(req, st_tie);
        require(t2 == 2U && r_tie.cluster_counters().last.mode == Mode::replicated_dp,
                "P2-3c: equal-cost/load tie-break must pick idle standalone {2} instead of splitting active pair {0,1}");
    }

    // Opus #2: clique-aware cluster_rejoin_worthwhile().
    {
        // Preserves existing 2-rank behavior when tp_cliques is empty.
        auto p_legacy = policy();
        require(!cluster_rejoin_worthwhile(p_legacy, {1, 50, true, true, 0b011ULL}), "rejoin legacy short");
        require(cluster_rejoin_worthwhile(p_legacy, {100, 50, true, true, 0b011ULL}), "rejoin legacy paid");

        // Policy with tp_cliques ONLY (lockstep_ms empty) and heterogeneous worker_local_ms.
        auto p_clique = policy();
        p_clique.curve.lockstep_ms.clear();
        p_clique.curve.local_ms = {10, 12, 14, 16};
        p_clique.curve.worker_local_ms = {
            {10, 12, 14, 16},
            {10, 12, 14, 16},
            {18, 22, 26, 30},
            {18, 22, 26, 30},
        };
        p_clique.curve.tp_cliques = {
            {0b0011ULL, {6.0, 11.0}},  // beats 10ms local
            {0b1100ULL, {11.0, 18.0}}, // beats 18ms local for {2,3}, even though > global local_ms[0]=10ms!
            {0b0101ULL, {9.9, 12.0}},  // loses to 10ms local after min_gain=0.03
        };
        validate_cluster_policy(p_clique);
        require(cluster_rejoin_worthwhile(p_clique, {100, 50, true, true, 0b0011ULL}),
                "Opus #2: tp_cliques-only fast clique {0,1} rejoin should be worthwhile");
        require(cluster_rejoin_worthwhile(p_clique, {100, 50, true, true, 0b1100ULL}),
                "Opus #2: heterogeneous clique {2,3} rejoin must compare against its own worker_local_ms");
        require(!cluster_rejoin_worthwhile(p_clique, {100, 50, true, true, 0b0101ULL}),
                "Opus #2: losing clique {0,2} rejoin must be rejected");
        require(!cluster_rejoin_worthwhile(p_clique, {100, 50, true, true, 0ULL}),
                "Opus #2: empty lockstep_ms without member_mask must return false");

        // Matched clique with unqualified width-1 price (0.0) must NOT fall back to global lockstep_ms.
        auto p_zero = p_clique;
        p_zero.curve.lockstep_ms = {5.0, 9.0};
        p_zero.curve.tp_cliques = {{0b0011ULL, {0.0, 9.0}}};
        require(!cluster_rejoin_worthwhile(p_zero, {100, 50, true, true, 0b0011ULL}),
                "Opus #2: matched clique with 0.0 width-1 price must not fall back to global lockstep_ms");

        // Router integration: after confirmed split, tp_cliques-only policy rejoins via g.mask.
        auto st = make_pair_plus_standalone();
        p_clique.rejoin_dwell_ms = 0;
        p_clique.curve.worker_local_ms = {{10, 12, 14, 16}, {10, 12, 14, 16}, {16, 20, 24, 28}};
        p_clique.curve.tp_cliques = {{0b011ULL, {6.0, 11.0}}};
        ReplicaRouter r_rejoin(3, options(p_clique));
        r_rejoin.confirm_ownership(0, false, 1);
        require(r_rejoin.place(req, st) == 0U && r_rejoin.cluster_counters().last.mode == Mode::lockstep_pair,
                "Opus #2: router must pass g.mask so tp_cliques-only group can rejoin after split");
    }

    // Carbon ceedeeaa P2-1: slower clique {2,3} enters lockstep_pair when fast {0,1} is busy/full,
    // and does NOT override idle fast {0}.
    {
        std::vector<ReplicaState> st(4);
        for (unsigned r = 0; r < 4; ++r) {
            st[r].healthy = true;
            st[r].worker_instance_id = "p2b-w-" + std::to_string(r);
            st[r].execution_identity = "fixture-v1";
            st[r].capacity.slots_total = 4;
            st[r].routed_at_probe = 0;
            if (r >= 2) {
                st[r].ownership_epoch = 0;
                st[r].joint = true;
                st[r].cluster = {"slow-pair", r - 2U, 4, strix::profile::Name::standard, true, true};
            }
        }
        auto p = policy();
        p.rejoin_dwell_ms = 0;
        p.curve.worker_local_ms = {
            {10, 12, 14, 16},
            {10, 12, 14, 16},
            {18, 22, 26, 30},
            {18, 22, 26, 30},
        };
        p.curve.tp_cliques = {{0b1100ULL, {11.0, 19.0}}};
        ReplicaRouter router(4, options(p));

        // Idle fast {0} (10 ms <= 11 ms) must NOT be overridden by slower clique {2,3}.
        const auto idle_sel = router.place(req, st);
        require(idle_sel == 0U && router.cluster_counters().last.mode == Mode::local_single,
                "ceedeeaa P2-1: slower clique {2,3} must not override idle fast worker {0}");
        router.finished(idle_sel, req);

        // When fast {0,1} are busy (next local step 12 ms > 11 ms), idle slower clique {2,3} enters lockstep_pair.
        st[0].capacity.slots_busy = 1;
        st[1].capacity.slots_busy = 1;
        const auto busy_sel = router.place(req, st);
        require(busy_sel == 2U && router.cluster_counters().last.mode == Mode::lockstep_pair &&
                router.cluster_counters().last.tp_mask == 0b1100ULL,
                "ceedeeaa P2-1: slower clique {2,3} must enter lockstep_pair when fast {0,1} are busy");
        router.finished(busy_sel, req);

        // When fast {0,1} are full, idle slower clique {2,3} enters lockstep_pair.
        st[0].capacity.slots_busy = 4;
        st[1].capacity.slots_busy = 4;
        const auto full_sel = router.place(req, st);
        require(full_sel == 2U && router.cluster_counters().last.mode == Mode::lockstep_pair &&
                router.cluster_counters().last.tp_mask == 0b1100ULL,
                "ceedeeaa P2-1: slower clique {2,3} must enter lockstep_pair when fast {0,1} are full");
        router.finished(full_sel, req);
    }

    // Carbon ceedeeaa P2-2: session bound to g.leader widens multi-lane joint group when profitable,
    // and sets drain->requested = 1ULL << g.leader when waiting (both leader and follower sessions).
    {
        auto st = make_pair_plus_standalone();
        auto p_widen = policy();
        p_widen.rejoin_dwell_ms = 0;
        p_widen.curve.worker_local_ms = {{10, 12, 14, 16}, {10, 12, 14, 16}, {10, 12, 14, 16}};
        p_widen.curve.tp_cliques = {{0b011ULL, {5.0, 5.5, 6.0, 6.5}}};
        ReplicaRouter r_widen(3, options(p_widen));
        r_widen.bind_session("sess-leader", 0);
        require(r_widen.place(req, st) == 0U, "ceedeeaa P2-2 widen lane 1");
        r_widen.first_token(0, req);
        require(r_widen.place(req, st) == 0U, "ceedeeaa P2-2 widen lane 2");
        r_widen.first_token(0, req);
        auto req_leader = req;
        req_leader.session_key = "sess-leader";
        require(r_widen.place(req_leader, st) == 0U && r_widen.last_reason() == RouteReason::session &&
                r_widen.cluster_counters().last.mode == Mode::lockstep_pair,
                "ceedeeaa P2-2: session bound to g.leader must widen profitable multi-lane joint group");

        auto p_wait = p_widen;
        p_wait.curve.tp_cliques = {{0b011ULL, {5.0, 5.5, 13.0, 16.0}}};
        ReplicaRouter r_wait(3, options(p_wait));
        r_wait.bind_session("sess-leader", 0);
        r_wait.bind_session("sess-follower", 1);
        require(r_wait.place(req, st) == 0U, "ceedeeaa P2-2 wait lane 1");
        r_wait.first_token(0, req);
        require(r_wait.place(req, st) == 0U, "ceedeeaa P2-2 wait lane 2");
        r_wait.first_token(0, req);
        AdmissionDrain drain;
        require(r_wait.place(req_leader, st, 0, &drain) == kNoReplica &&
                r_wait.last_reason() == RouteReason::saturated && drain.requested == (1ULL << 0),
                "ceedeeaa P2-2: waiting g.leader session must set drain->requested = 1ULL << g_leader");
        auto req_follower = req;
        req_follower.session_key = "sess-follower";
        require(r_wait.place(req_follower, st, 0, &drain) == kNoReplica &&
                r_wait.last_reason() == RouteReason::saturated && drain.requested == (1ULL << 0),
                "ceedeeaa P2-2: waiting follower session must set drain->requested = 1ULL << g_leader");
    }

    // Carbon ceedeeaa P3-1: excluded or broken-group worker load is omitted from demand.requests.
    {
        auto st = make_pair_plus_standalone();
        auto p = policy();
        p.curve.worker_local_ms = {{10, 12, 14, 16}, {10, 12, 14, 16}, {10, 12, 14, 16}};
        p.curve.tp_cliques = {{0b011ULL, {6.5, 11.0, 13.0, 16.0}}};
        ReplicaRouter router(3, options(p));

        // Broken group follower {1} (rank 0 unhealthy) has slots_busy = 2: omitted from demand.requests.
        st[0].healthy = false;
        st[1].capacity.slots_busy = 2;
        const auto placed_broken = router.place(req, st);
        require(placed_broken == 2U && router.cluster_counters().last.requests == 1U &&
                router.cluster_counters().last.mode == Mode::local_single,
                "ceedeeaa P3-1: broken-group worker load must be omitted from demand.requests");
        router.finished(placed_broken, req);

        // Excluded worker {2} has slots_busy = 2: omitted from demand.requests.
        st[0].healthy = true;
        st[1].capacity.slots_busy = 0;
        st[2].capacity.slots_busy = 2;
        const auto placed_excl = router.place(req, st, /*excluded=*/1ULL << 2);
        require(placed_excl == 0U && router.cluster_counters().last.requests == 1U &&
                router.cluster_counters().last.mode == Mode::lockstep_pair,
                "ceedeeaa P3-1: excluded worker load must be omitted from demand.requests");
        router.finished(placed_excl, req);
    }
}

void ring_curve_table_tests() {
    auto p = policy();
    p.curve.lockstep_ms.clear(); // measured RingCurve qualifies ring prefill independent of lockstep decode
    p.prefill_ms_per_ktok = 100.0;
    p.pair_prefill_ms_per_ktok = 0.0;
    p.long_prefill_tokens = 2048;
    p.min_gain = 0.03;
    p.pair_setup_ms = 50.0;
    p.ring_peer_opportunity_ms = 40.0;
    p.allow_ring_prefill_dp_decode = true;
    p.curve.ring_curves = {
        {2U, 2U, 2048U, 260.0, 0ULL}, // N=2, K=2, W=2048 (1 round)
        {2U, 4U, 2048U, 520.0, 0ULL}, // N=2, K=4, W=2048 (2 rounds)
    };
    validate_cluster_policy(p);

    // JSON round-trip preserves ring_curves and ring_peer_opportunity_ms; empty/zero omits them.
    {
        const auto j = cluster_policy_json(p);
        require(j.find("ring_curves") && j.find("ring_peer_opportunity_ms"),
                "ring_curves / ring_peer_opportunity_ms missing from policy JSON");
        const auto parsed = parse_cluster_policy(parse_json_unique(j.dump()));
        require(cluster_policy_json(parsed).dump() == j.dump(), "RingCurve policy JSON round trip");
        require(parsed.curve.ring_curves.size() == 2U &&
                parsed.curve.ring_curves[0].world == 2U &&
                parsed.curve.ring_curves[0].windows == 2U &&
                parsed.curve.ring_curves[0].width == 2048U &&
                std::abs(parsed.curve.ring_curves[0].ring_ms - 260.0) < 1e-9 &&
                std::abs(parsed.ring_peer_opportunity_ms - 40.0) < 1e-9,
                "RingCurve fields corrupted after JSON round trip");

        auto plain = policy();
        const auto plain_j = cluster_policy_json(plain);
        require(!plain_j.find("ring_curves") && !plain_j.find("ring_peer_opportunity_ms"),
                "empty ring_curves / zero ring_peer_opportunity_ms leaked into JSON");

        // Reject invalid RingCurve entries and invalid ring_peer_opportunity_ms.
        const auto must_reject = [](ClusterPolicy bad, const char* msg) {
            bool threw = false;
            try { validate_cluster_policy(bad); } catch (const std::invalid_argument&) { threw = true; }
            require(threw, msg);
        };
        auto bad = p; bad.curve.ring_curves[0].world = 1U; must_reject(bad, "world < 2 admitted");
        bad = p; bad.curve.ring_curves[0].windows = 1U; must_reject(bad, "windows < 2 admitted");
        bad = p; bad.curve.ring_curves[0].width = 0U; must_reject(bad, "width == 0 admitted");
        bad = p; bad.curve.ring_curves[0].ring_ms = 0.0; must_reject(bad, "ring_ms == 0 admitted");
        bad = p; bad.curve.ring_curves[0].member_mask = 0b111ULL; must_reject(bad, "member_mask popcount != world admitted");
        bad = p; bad.ring_peer_opportunity_ms = -1.0; must_reject(bad, "negative ring_peer_opportunity_ms admitted");
        bad = p; bad.memory_fit_single_node = false; must_reject(bad, "ring_curves with sharded_required admitted");
    }

    ClusterDemand d{1, false, true, false, true};
    d.ring_prefill_capable = true;
    d.output_tokens = 64;

    // 1. K >= 2 gate: prompt = 2048 with W = 2048 yields K = 1 -> ring rejected.
    d.prompt_tokens = 2048;
    const auto k1 = choose_cluster_mode(p, d);
    require(k1.mode == Mode::local_single && !k1.prefill_ring, "K=1 must not select ring prefill");

    // 2. Even K=2 (prompt = 4096): total = 50 + 260 + 40 = 350, 350 * 1.03 = 360.5 < local 409.6 -> ring wins!
    d.prompt_tokens = 4096;
    const auto k2 = choose_cluster_mode(p, d);
    require(k2.mode == Mode::local_single && k2.prefill_ring &&
            k2.reason == "ring_prefill_dp_decode" &&
            k2.ring_world == 2U && k2.ring_windows == 2U && k2.ring_width == 2048U,
            "even K=2 measured RingCurve must select prefill_ring");
    near(k2.ring_ms, 350.0);
    ClusterCounters cc;
    cc.record(k2);
    const auto cc_j = cc.json();
    const auto* last_j = cc_j.find("last");
    require(last_j && last_j->find("prefill_ring")->as_bool() &&
            last_j->find("ring_world")->as_int() == 2 &&
            last_j->find("ring_windows")->as_int() == 2 &&
            last_j->find("ring_width")->as_int() == 2048,
            "ClusterCounters JSON must emit measured ring_world/ring_windows/ring_width");

    // 3. Odd-window penalty at K=3 (prompt = 6144, W=2048): ceil(3/2)=2 rounds -> base 520 ms.
    //    total = 50 + 520 + 40 = 610, 610 * 1.03 = 628.3 > local 614.4 -> rejected!
    d.prompt_tokens = 6144;
    const auto k3_odd = choose_cluster_mode(p, d);
    require(k3_odd.mode == Mode::local_single && !k3_odd.prefill_ring,
            "odd K=3 window must pay ceil(K/N) odd-window penalty and stay local");

    // 4. Even K=4 (prompt = 8192, W=2048): total = 50 + 520 + 40 = 610, 610 * 1.03 = 628.3 < local 819.2 -> wins!
    d.prompt_tokens = 8192;
    const auto k4_even = choose_cluster_mode(p, d);
    require(k4_even.mode == Mode::local_single && k4_even.prefill_ring &&
            k4_even.ring_windows == 4U && k4_even.ring_width == 2048U,
            "even K=4 measured RingCurve must select prefill_ring");

    // 5. Multi-width choice: adding W=1024 at K=6 (even) rescues prompt = 6144 where W=2048 (K=3 odd) lost!
    auto p_multi_w = p;
    p_multi_w.curve.ring_curves.push_back({2U, 6U, 1024U, 420.0, 0ULL});
    d.prompt_tokens = 6144;
    const auto k6_alt = choose_cluster_mode(p_multi_w, d);
    require(k6_alt.mode == Mode::local_single && k6_alt.prefill_ring &&
            k6_alt.ring_width == 1024U && k6_alt.ring_windows == 6U,
            "smaller width W=1024 with even K=6 must beat odd K=3 at W=2048");

    // 6. Slowest-rank pacing: fast local node (100 ms/ktok) paired with slow peer (180 ms/ktok) loses!
    d.prompt_tokens = 4096;
    d.worker_prefill_ms_per_ktok = {100.0, 180.0};
    const auto slow_peer = choose_cluster_mode(p, d);
    require(slow_peer.mode == Mode::local_single && !slow_peer.prefill_ring,
            "slowest-rank pacing must reject ring prefill when slow peer drags ring past local");

    // 7. 3-node heterogeneous {100, 100, 200}: world=2 uses fast pair {0,1} (factor 1.0) and beats world=3 (factor 2.0).
    auto p_n3 = p;
    p_n3.curve.ring_curves.push_back({3U, 3U, 2048U, 210.0, 0ULL});
    p_n3.curve.ring_curves.push_back({3U, 6U, 2048U, 410.0, 0ULL});
    ClusterDemand d3{1, false, true, false, true};
    d3.ring_prefill_capable = true;
    d3.local_limits = {4, 4, 4};
    d3.prompt_tokens = 8192;
    d3.worker_prefill_ms_per_ktok = {100.0, 100.0, 200.0};
    const auto n3_choice = choose_cluster_mode(p_n3, d3);
    require(n3_choice.mode == Mode::local_single && n3_choice.prefill_ring && n3_choice.ring_world == 2U,
            "3-node heterogeneous ring must pick world=2 fast pair over slow-rank-paced world=3");

    // 8. Dynamic peer opportunity cost tips borderline win back to local.
    d.worker_prefill_ms_per_ktok.clear();
    d.prompt_tokens = 4096;
    d.ring_peer_opportunity_ms = 50.0; // total = 50 + 260 + 40 + 50 = 400 -> 400 * 1.03 = 412 > 409.6
    const auto high_opp = choose_cluster_mode(p, d);
    require(high_opp.mode == Mode::local_single && !high_opp.prefill_ring,
            "peer opportunity cost must reject borderline ring prefill");

    // 9. Clean fallback to linear pair_prefill_ms_per_ktok when ring_curves is empty.
    auto p_lin = policy();
    p_lin.curve.lockstep_ms[0] = 10.1;
    p_lin.pair_prefill_ms_per_ktok = 50.0;
    p_lin.allow_ring_prefill_dp_decode = true;
    ClusterDemand d_lin{1, true, true, false, true};
    d_lin.prompt_tokens = 8192;
    d_lin.output_tokens = 64;
    const auto lin = choose_cluster_mode(p_lin, d_lin);
    require(lin.mode == Mode::local_single && lin.prefill_ring && lin.ring_width == 0U,
            "empty ring_curves must fall back cleanly to linear pair_prefill_ms_per_ktok");
}
} // namespace

static void replica_batch_prices() {
    auto uneven = policy();
    uneven.curve.worker_local_ms = {{10, 19, 19}, {10}, {20}};
    // The second lane alone adds less than opening worker 2. A third
    // lane at the same step time makes the complete batch win.
    const auto best = choose_cluster_mode(uneven, {4});
    require(best.dp_active_mask == 3 && best.dp_lanes[0] == 3, "compare complete batch rates");
    near(best.dp_tokens_s, 3000.0 / 19 + 100);

    ClusterDemand queued{};
    queued.requests = 16;
    queued.batch_size = 2;
    queued.local_limits = {6, 6, 5};
    const auto large = choose_cluster_mode(policy(), queued);
    require(large.dp_lanes[0] == 6 && large.dp_lanes[1] == 6 && large.dp_lanes[2] == 5,
            "larger queued cohorts retain the greedy allocation");

    for (const unsigned c : {4U, 8U, 16U}) {
        auto p = policy();
        const unsigned wide = c - 1;
        std::vector<double> sparse(wide, 0.0);
        sparse.front() = 10;
        sparse.back() = 15;
        p.curve.worker_local_ms = {sparse, {10}, {20}};
        validate_cluster_policy(p);
        ClusterDemand demand{};
        demand.requests = c;
        demand.local_limits = {wide, 1, 1};
        const auto split = choose_cluster_mode(p, demand);
        require(split.dp_active_mask == 3 && split.dp_lanes[0] == wide && split.dp_lanes[1] == 1,
                "use qualified wide batch even with missing intermediate widths");
        near(split.dp_tokens_s, 1000.0 * wide / 15 + 100);
        near(split.dp_worst_ms, 15);

        demand.local_limits[0] = wide - 1;
        const auto capped = choose_cluster_mode(p, demand);
        require(!capped.dp_active_mask && !capped.dp_tokens_s, "never fill a hole or exceed the slot cap");

        p.curve.worker_local_ms[0].assign(wide, 10);
        const auto dense = choose_cluster_mode(p, demand);
        require(dense.dp_active_mask == 7 && dense.dp_lanes[0] == wide - 1,
                "dense curves fill all available slots");
    }
}

int main() try {
    replica_batch_prices();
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
    pressure_prices();
    protect_decode();
    simulation();
    heterogeneous_n_node_projection();
    n_node_decisions_and_hybrid_pd();
    n_node_router_placement();
    router_p2_and_rejoin_tests();
    ring_curve_table_tests();
    std::cout << "adaptive cluster tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
