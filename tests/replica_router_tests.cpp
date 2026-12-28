#include "strix/serve/replica_router.hpp"
#include "strix/serve/json.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _MSC_VER
#include <crtdbg.h>
#include <cstdlib>
#endif

namespace {
using namespace strix::serve;

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

ReplicaState replica(std::uint64_t busy, std::uint64_t queued = 0, bool healthy = true) {
    ReplicaState s;
    s.capacity.slots_total = 8;
    s.capacity.slots_busy = busy;
    s.capacity.queue_depth = queued;
    s.healthy = healthy;
    return s;
}

// A prompt of `blocks` full 64-byte blocks: the first `shared` come from `family`, the rest from `tail`.
std::string prompt(char family, std::size_t shared, char tail, std::size_t blocks) {
    std::string out;
    for (std::size_t b = 0; b < blocks; ++b)
        out += std::string(63, b < shared ? family : tail) + static_cast<char>('0' + b % 10);
    return out;
}

RouteRequest request(std::string_view prompt_bytes, std::string_view session = {}) {
    RouteRequest r;
    r.session_key = session;
    r.prompt_bytes = prompt_bytes;
    r.estimated_tokens = prompt_bytes.size() / 4;
    return r;
}

void least_load() {
    ReplicaRouter router(2, 256, 64);
    std::vector<ReplicaState> states{replica(0), replica(0)};
    require(router.place(request("a"), states) == 0, "equal load goes to the lower index");
    require(router.last_reason() == RouteReason::load, "reason is load");
    // The first placement is not in the reported state yet: the router's own count must spread the burst.
    require(router.place(request("b"), states) == 1, "second request of a burst goes to the other replica");
    require(router.inflight(0) == 1 && router.inflight(1) == 1, "in-flight count");
    router.finished(0, request("a"));
    router.finished(1, request("b"));
    router.finished(1, request("b"));
    require(router.inflight(0) == 0 && router.inflight(1) == 0, "finished never underflows");

    states = {replica(3, 2), replica(4, 0)};
    require(router.place(request("c"), states) == 1, "busy + queued decides");
    router.finished(1, request("c"));
    states = {replica(2), replica(2)};
    states[0].ewma_ms_per_token = 20; states[1].ewma_ms_per_token = 12;
    require(router.place(request("d"), states) == 1, "equal load: the faster replica");
    router.finished(1, request("d"));
}

// A front end that probes through the router records its own in-flight count at the probe (routed_at_probe): the
// reported load then counts only work placed elsewhere, and the router's own requests are counted live.
void probe_snapshot() {
    ReplicaRouter router(2, 256, 64);
    std::vector<ReplicaState> states{replica(0), replica(0)};
    states[0].routed_at_probe = 0; states[1].routed_at_probe = 0;
    std::size_t placed[2] = {0, 0};
    for (int i = 0; i < 16; ++i) ++placed[router.place(request("burst"), states)];
    require(placed[0] == 8 && placed[1] == 8, "a burst of 16 on idle replicas splits 8 / 8");
    // The probe saw 8 busy on each, all placed by this router; then replica 0 finished all of its requests.
    states = {replica(8), replica(8)};
    states[0].routed_at_probe = 8; states[1].routed_at_probe = 8;
    for (int i = 0; i < 8; ++i) router.finished(0, request("burst"));
    placed[0] = placed[1] = 0;
    for (int i = 0; i < 8; ++i) ++placed[router.place(request("next"), states)];
    require(placed[0] == 8 && placed[1] == 0, "a stale report of the router's own finished requests does not hold a replica back");
    for (int i = 0; i < 8; ++i) { router.finished(0, request("next")); router.finished(1, request("burst")); }
    // Work placed outside the router (a direct client) still counts until the next probe.
    states = {replica(6), replica(0)};
    states[0].routed_at_probe = 0; states[1].routed_at_probe = 0;
    placed[0] = placed[1] = 0;
    for (int i = 0; i < 6; ++i) ++placed[router.place(request("ext"), states)];
    require(placed[0] == 0 && placed[1] == 6, "untracked work at the probe is counted");
    for (int i = 0; i < 6; ++i) router.finished(1, request("ext"));
    // Without a snapshot the previous rule (maximum of reported and own) applies.
    states = {replica(8), replica(8)};
    require(router.place(request("old"), states) == 0 && router.place(request("old"), states) == 0,
        "unset snapshot keeps the maximum rule (own placements hidden under the report until the next probe)");
    router.finished(0, request("old")); router.finished(0, request("old"));
    // The overflow sentinel of a report stays the largest load.
    states = {replica(~0ULL, 1), replica(3)};
    states[0].routed_at_probe = 0; states[1].routed_at_probe = 0;
    require(router.place(request("ovf"), states) == 1, "an overflowing report is never preferred");
    router.finished(1, request("ovf"));
}

void test_pair_capacity() {
    ReplicaRouter router(2, 256, 64, false, true);
    std::array<ReplicaState, 2> states{};
    states[0].healthy = states[1].healthy = true;
    states[0].capacity = fixed_slot_capacity(4, 1, 0, 100);
    states[1].capacity = fixed_slot_capacity(4, 1, 0, 200);
    require(router.place(request("more KV"), states) == 1, "equal load favors greater free KV");
    router.finished(1, request("more KV"));
    states[1].capacity.queue_depth = 1;
    require(router.place(request("less queued"), states) == 0, "queued requests outweigh free KV");
    router.finished(0, request("less queued"));
    states[1].capacity = fixed_slot_capacity(5, 1, 0, {});
    require(router.place(request("more slots"), states) == 1, "unknown KV uses materialized lane capacity");
    require(fixed_slot_capacity(2, 3, 0, 500).kv_bytes_free == 0, "overbooked lanes have no free credit");
    require(!fixed_slot_capacity(2, 0, 0, UINT64_MAX).kv_bytes_free, "overflow does not advertise credit");
}

void work_aware_placement() {
    ReplicaRouter router(2, 256, 64, true);
    std::vector<ReplicaState> states{replica(0), replica(0)};
    const std::string common = prompt('p', 2, 'a', 2);
    const RouteRequest long_job{"session", common, 8192}, short_job{{}, common, 16};
    require(router.place(long_job, states) == 0, "initial work tie");
    require(router.place(short_job, states) == 1, "short request avoids the long request despite prefix affinity");
    require(router.place(short_job, states) == 1, "outstanding work separates equal request counts");
    require(router.place(long_job, states) == 0, "work-aware routing preserves named session affinity");
    router.finished(0, long_job);
    router.finished(0, long_job);
    require(router.place(short_job, states, 1U) == 1, "work-aware routing honors connection exclusion");
    require(router.place(short_job, states) == 0 && router.last_reason() == RouteReason::prefix,
            "releasing requests returns capacity and the hot prefix");
    router.finished(0, short_job);
    states[0] = replica(0, 10);
    require(router.place(short_job, states) == 1, "externally queued work is included");
}

void session_stickiness() {
    ReplicaRouter router(2, 256, 64);
    std::vector<ReplicaState> states{replica(5), replica(0)};
    require(router.place(request("hello", "conv-1"), states) == 1, "new session goes to the least loaded replica");
    router.finished(1, request("hello", "conv-1"));
    // The holder is now much busier; a named session still returns to it (its state lives there).
    states = {replica(0), replica(7, 4)};
    require(router.place(request("hello again", "conv-1"), states) == 1, "session stays on its replica");
    require(router.last_reason() == RouteReason::session, "reason is session");
    router.finished(1, request("hello again", "conv-1"));
    require(router.place(request("other", "conv-2"), states) == 0, "another session is placed by load");
    router.finished(0, request("other", "conv-2"));

    // Holder unhealthy: the session moves and is re-bound.
    states = {replica(6), replica(0, 0, false)};
    require(router.place(request("x", "conv-1"), states) == 0, "session moves off an unhealthy replica");
    router.finished(0, request("x", "conv-1"));
    states = {replica(6), replica(0)};
    require(router.place(request("y", "conv-1"), states) == 0, "session is re-bound to the new replica");
    router.finished(0, request("y", "conv-1"));
}

// Two session ids that share a table slot must not replace each other, a control request never writes a binding
// and a deleted session is forgotten.
void session_table() {
    // A table of 8 slots holds 8 sessions, whatever their hashes (direct-mapped, 8 ids in 8 slots collide).
    ReplicaRouter router(2, 8, 64);
    std::vector<std::string> ids;
    for (int i = 0; i < 8; ++i) ids.push_back("conversation-" + std::to_string(i));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        // Steer session i to replica i % 2 by load.
        const std::vector<ReplicaState> steer{replica(i % 2 ? 4 : 0), replica(i % 2 ? 0 : 4)};
        require(router.place(request("turn 1", ids[i]), steer) == i % 2, "a new session is placed by load");
        router.finished(i % 2, request("turn 1", ids[i]));
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        // The load now points the other way: only the binding can return the session to its replica.
        const std::vector<ReplicaState> opposite{replica(i % 2 ? 0 : 4), replica(i % 2 ? 4 : 0)};
        require(router.place(request("turn 2", ids[i]), opposite) == i % 2 && router.last_reason() == RouteReason::session,
            "every session of a full table still returns to its replica");
        router.finished(i % 2, request("turn 2", ids[i]));
        require(router.session_replica(ids[i]) == i % 2, "the binding is readable");
    }
    // A ninth session takes the place of the least recently used one, not of an arbitrary hash neighbour.
    const std::vector<ReplicaState> idle{replica(0), replica(0)};
    require(router.place(request("turn 3", ids[0]), idle) == 0, "session 0 is used again");
    router.finished(0, request("turn 3", ids[0]));
    require(router.place(request("new", "conversation-8"), idle) == 0, "a ninth session");
    router.finished(0, request("new", "conversation-8"));
    require(router.session_replica(ids[1]) == kNoReplica && router.session_replica(ids[0]) == 0 &&
            router.session_replica("conversation-8") == 0, "the least recently used binding gives way");
    for (std::size_t i = 2; i < ids.size(); ++i)
        require(router.session_replica(ids[i]) == i % 2, "the other bindings are untouched");

    // A control request follows a binding and never writes or moves one.
    ReplicaRouter control_router(2, 64, 64);
    auto command = request("", "ghost");
    command.holds_slot = false;
    require(control_router.place(command, idle) == 0 && control_router.last_reason() == RouteReason::load,
        "a command for an unknown session is placed by load");
    require(control_router.session_replica("ghost") == kNoReplica, "and leaves no binding (the worker may answer 404)");
    std::vector<ReplicaState> states{replica(3), replica(0)};
    require(control_router.place(request("hello", "ghost"), states) == 1, "the session's first generation is placed by load");
    control_router.finished(1, request("hello", "ghost"));
    states = {replica(0), replica(3)};
    require(control_router.place(command, states) == 1 && control_router.last_reason() == RouteReason::session,
        "a command follows the binding a generation made");
    require(control_router.place(command, states, 0b10) == 0 && control_router.session_replica("ghost") == 1,
        "a command that had to go elsewhere does not move the binding");
    // Nor does a control request record its body as a cached prompt.
    const auto body = prompt('T', 4, 'T', 4);
    auto tokenize = request(body);
    tokenize.holds_slot = false;
    const auto at = control_router.place(tokenize, states);
    require(at < 2 && control_router.matching_blocks(body, at) == 0, "a control request leaves no prefix behind");

    // Front-end bindings: a session command that succeeded binds, a delete releases.
    control_router.bind_session("restored", 1);
    require(control_router.place(request("r", "restored"), states) == 1 && control_router.last_reason() == RouteReason::session,
        "a bound session is followed");
    control_router.finished(1, request("r", "restored"));
    control_router.release_session("restored");
    require(control_router.session_replica("restored") == kNoReplica &&
            control_router.place(request("r", "restored"), states) == 0 && control_router.last_reason() == RouteReason::load,
        "a released session is placed like a new one");
    control_router.finished(0, request("r", "restored"));
    control_router.bind_session("out of range", 7);
    control_router.bind_session("", 0);
    require(control_router.session_replica("out of range") == kNoReplica && control_router.session_replica("") == kNoReplica,
        "invalid bindings are ignored");
    // forget() drops the bindings of one replica only.
    control_router.forget(1);
    require(control_router.session_replica("ghost") == kNoReplica && control_router.session_replica("restored") == 0,
        "a restarted replica loses its sessions, the other keeps its own");
}

// One conversation: `blocks` full 64-byte blocks, every one unique to (id, block).
std::string conversation(std::size_t id, std::size_t blocks) {
    std::string out;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::string block = "conv " + std::to_string(id) + " block " + std::to_string(b) + " ";
        block.resize(64, static_cast<char>('a' + (id + b) % 26));
        out += block;
    }
    return out;
}

// Every request writes all its blocks into the fixed-size 4-way set-associative LRU prefix table, so under
// oversubscribed concurrent traffic some blocks of a long conversation are evicted by newer prompts. The deepest
// recorded block proves the whole prefix; an evicted block in front of it must not end the match.
void chain_survives_overwritten_blocks() {
    {
        // One conversation, and unrelated traffic until its first block is gone while a deeper one is still there.
        ReplicaRouter router(2, 64, 64);
        const auto base = conversation(1000, 24);
        std::vector<ReplicaState> states{replica(1), replica(0)};
        require(router.place(request(base), states) == 1, "the conversation starts on replica 1");
        router.finished(1, request(base));
        require(router.matching_blocks(base, 1) == 24, "every block recorded");
        states = {replica(0), replica(4)};
        // A hole: a block whose slot another prompt took, in front of a block that is still recorded.
        const auto hole = [&] {
            const std::size_t deepest = router.matching_blocks(base, 1);
            for (std::size_t d = 1; d < deepest; ++d)
                if (router.matching_blocks(base.substr(0, d * 64), 1) != d) return deepest >= 12;
            return false;
        };
        bool punched = false;
        for (std::size_t other = 0; other < 64 && !punched; ++other) {
            const auto noise = conversation(2000 + other, 1);
            require(router.place(request(noise), states) == 0, "unrelated traffic goes to replica 0");
            router.finished(0, request(noise));
            punched = hole();
        }
        require(punched, "unrelated prompts replaced a block of the conversation and left a deeper one");
        // The next turn: the same conversation plus two new blocks, both replicas equally loaded.
        const auto next = base + conversation(1001, 2);
        states = {replica(0), replica(0)};
        require(router.place(request(next), states) == 1 && router.last_reason() == RouteReason::prefix,
            "the turn returns to the replica that holds the conversation although a block in front of its deepest one was replaced");
        router.finished(1, request(next));
        require(router.matching_blocks(next, 1) == 26 && router.matching_blocks(next, 0) == 0, "and the chain is whole again");
    }
    // 32 interleaved conversations of 200 blocks each in the default 4096-slot 4-way LRU table (6400 blocks for 4096
    // slots): the table is oversubscribed so many first blocks are evicted, yet every follow-up turn returns to the
    // replica of its previous turn via surviving deeper blocks.
    for (const WorkPolicy policy : {WorkPolicy::count, WorkPolicy::tokens, WorkPolicy::priced}) {
        ReplicaRouterOptions options;
        options.block_bytes = 64;
        options.work = policy;
        ReplicaRouter router(2, options);
        constexpr std::size_t conversations = 32, blocks = 200;
        std::vector<std::string> text(conversations);
        const std::vector<ReplicaState> idle{replica(0), replica(0)};
        for (std::size_t c = 0; c < conversations; ++c) {
            text[c] = conversation(c, blocks);
            const std::vector<ReplicaState> steer{replica(c % 2 ? 2 : 0), replica(c % 2 ? 0 : 2)};
            require(router.place(request(text[c]), steer) == c % 2, "first turn placed by load");
            router.finished(c % 2, request(text[c]));
        }
        std::size_t replaced = 0;
        for (std::size_t c = 0; c < conversations; ++c)
            replaced += router.matching_blocks(text[c].substr(0, 64), c % 2) == 0 ? 1U : 0U;
        require(replaced >= conversations / 4, "the table is under pressure: many first blocks were replaced");
        for (std::size_t turn = 1; turn <= 3; ++turn)
            for (std::size_t c = 0; c < conversations; ++c) {
                text[c] += conversation(1000 * turn + c, 2);
                require(router.place(request(text[c]), idle) == c % 2 && router.last_reason() == RouteReason::prefix,
                    "a long conversation keeps its replica under concurrent traffic");
                router.finished(c % 2, request(text[c]));
            }
    }
}

void prefix_affinity() {
    ReplicaRouter router(2, 1024, 64);
    const auto base = prompt('A', 4, 'A', 4);
    std::vector<ReplicaState> states{replica(1), replica(0)};
    require(router.place(request(base), states) == 1, "first sight: least loaded");
    router.finished(1, request(base));
    require(router.matching_blocks(base, 1) == 4 && router.matching_blocks(base, 0) == 0, "chain recorded");

    // Same first three blocks, different tail: goes where the prefix is, even one slot busier.
    const auto sibling = prompt('A', 3, 'B', 6);
    states = {replica(0), replica(1)};
    require(router.place(request(sibling), states) == 1, "prefix affinity within one slot of imbalance");
    require(router.last_reason() == RouteReason::prefix, "reason is prefix");
    router.finished(1, request(sibling));

    // More than one slot busier: the imbalance rule overrides affinity, and the other replica learns the prefix.
    states = {replica(0), replica(2)};
    require(router.place(request(sibling), states) == 0, "imbalance overrides affinity");
    require(router.last_reason() == RouteReason::load, "override is a load placement");
    router.finished(0, request(sibling));
    require(router.matching_blocks(sibling, 0) == 6, "second replica now holds the chain");

    // Both hold the sibling prefix: the less loaded of the holders.
    states = {replica(1), replica(2)};
    require(router.place(request(sibling), states) == 0, "among holders, the less loaded");
    router.finished(0, request(sibling));

    // Longest chain wins: replica 1 holds 4 blocks of `base`, replica 0 only its first 3.
    states = {replica(0), replica(1)};
    require(router.place(request(base), states) == 1, "longest matching chain wins");
    router.finished(1, request(base));

    // A burst on one hot prefix cannot pile up: in-flight placements count as load.
    states = {replica(0), replica(0)};
    ReplicaRouter burst(2, 1024, 64);
    std::size_t on[2] = {0, 0};
    for (int i = 0; i < 8; ++i) ++on[burst.place(request(base), states)];
    require(on[0] + on[1] == 8 && on[0] >= 3 && on[1] >= 3, "a hot prefix burst is spread within the imbalance bound");

    // A prompt shorter than one block has no affinity.
    require(router.matching_blocks("short", 0) == 0, "partial block is not hashed");
    // An unrelated prompt matches nothing.
    require(router.matching_blocks(prompt('Z', 4, 'Z', 4), 0) == 0 && router.matching_blocks(prompt('Z', 4, 'Z', 4), 1) == 0,
        "unrelated prompt has no chain");
}

void unhealthy_and_excluded() {
    ReplicaRouter router(3, 256, 64);
    const auto base = prompt('C', 4, 'C', 4);
    std::vector<ReplicaState> states{replica(0), replica(0), replica(0)};
    require(router.place(request(base), states) == 0, "placed on 0");
    router.finished(0, request(base));
    states[0].healthy = false;
    require(router.place(request(base), states) == 1, "prefix holder unhealthy: skipped");
    router.finished(1, request(base));
    states[0].healthy = true;
    require(router.place(request(base), states, 0b011) == 2, "excluded replicas are never chosen");
    router.finished(2, request(base));
    states[0].healthy = states[1].healthy = states[2].healthy = false;
    require(router.place(request(base), states) == kNoReplica, "no healthy replica");
    require(router.last_reason() == RouteReason::none, "no placement, no reason");
    require(router.inflight(0) + router.inflight(1) + router.inflight(2) == 0, "nothing recorded without a placement");
    states[2].healthy = true;
    require(router.place(request(base), states, 0b100) == kNoReplica, "only healthy replica excluded");

    router.forget(2);
    require(router.matching_blocks(base, 2) == 0 && router.matching_blocks(base, 1) == 4, "forget drops one replica only");

    bool rejected = false;
    try { (void)router.place(request(base), std::span<const ReplicaState>(states.data(), 2)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "state count must match");
    rejected = false;
    try { ReplicaRouter bad(0); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "zero replicas rejected");
}

void status_and_request_parsing() {
    auto s = replica_state_from_status(
        R"({"state":"ready","capacity":{"slots_total":8,"slots_busy":3,"kv_bytes_free":null,"queue_depth":2}})");
    require(s && s->healthy && s->capacity.slots_total == 8 && s->capacity.slots_busy == 3
        && s->capacity.queue_depth == 2 && !s->capacity.kv_bytes_free, "status parsed");
    s = replica_state_from_status(R"({"state":"generating","capacity":{"slots_total":1,"slots_busy":1,"kv_bytes_free":4096,"queue_depth":0}})");
    require(s && s->healthy && s->capacity.kv_bytes_free && *s->capacity.kv_bytes_free == 4096, "kv bytes parsed");
    s = replica_state_from_status(R"({"state":"draining","capacity":{"slots_total":8,"slots_busy":0,"queue_depth":0}})");
    require(s && !s->healthy, "draining replica takes no new request");
    s = replica_state_from_status(R"({"state":"failed","capacity":{"slots_total":8}})");
    require(s && !s->healthy, "failed replica is unhealthy");
    s = replica_state_from_status(R"({"state":"ready"})");
    require(s && !s->healthy, "no capacity: not routable");
    require(!replica_state_from_status("not json") && !replica_state_from_status("[1]"), "non-object status rejected");

    RouteKeyStorage a, b, c;
    const auto ra = route_request_from_http("/v1/chat/completions", "",
        R"({"model":"m","messages":[{"role":"system","content":"S"},{"role":"user","content":"one"}],"stream":true})", a);
    const auto rb = route_request_from_http("/v1/chat/completions", "",
        R"({"stream":false,"messages":[{"role":"system","content":"S"},{"role":"user","content":"one"},{"role":"assistant","content":"two"}],"model":"m"})", b);
    require(ra.session_key.empty() && !ra.prompt_bytes.empty(), "prompt bytes from messages");
    // Shared leading messages give shared leading bytes whatever the member order of the request.
    require(rb.prompt_bytes.substr(0, ra.prompt_bytes.size() - 1) == ra.prompt_bytes.substr(0, ra.prompt_bytes.size() - 1),
        "conversation prefix is a byte prefix");
    require(ra.estimated_tokens == ra.prompt_bytes.size() / 4, "token estimate");
    auto bounded = route_request_from_http("/v1/responses", "", R"({"input":"ABCD","max_output_tokens":512})", c);
    require(bounded.estimated_tokens == bounded.prompt_bytes.size() / 4 + 512, "estimate includes explicit generation budget");

    auto rc = route_request_from_http("/v1/sessions/alpha/generate", "hdr", R"({"prompt":"p"})", c);
    require(rc.session_key == "alpha", "session id from the path");
    rc = route_request_from_http("/v1/completions", "hdr", R"({"prompt":"p","session_id":"body"})", c);
    require(rc.session_key == "hdr", "session header before body field");
    rc = route_request_from_http("/v1/completions", "", R"({"prompt":"p","session_id":"body"})", c);
    require(rc.session_key == "body" && rc.prompt_bytes == "\"p\"", "session id from the body");
    rc = route_request_from_http("/v1/completions", "", "raw bytes", c);
    require(rc.session_key.empty() && rc.prompt_bytes == "raw bytes", "non-JSON body is hashed as is");
    rc = route_request_from_http("/v1/models", "", "", c);
    require(rc.session_key.empty() && rc.prompt_bytes.empty(), "empty request");
}

// A deterministic base64 payload of `bytes` characters (valid alphabet, varied content).
std::string base64_payload(std::size_t bytes, std::uint32_t seed) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out(bytes, 'A');
    std::uint32_t x = seed * 2654435761U + 1U;
    for (char& c : out) {
        x = x * 1664525U + 1013904223U;
        c = alphabet[(x >> 24U) & 63U];
    }
    return out;
}

std::string image_chat(std::string_view text, const std::string& url, std::string_view tail = {}) {
    std::string body = R"({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":")";
    body += text;
    body += R"("},{"type":"image_url","image_url":{"url":")";
    body += url;
    body += R"("}}]})";
    body += tail;
    body += R"(],"max_tokens":256})";
    return body;
}

// Inline images enter the routing key as a digest: a 2 MiB base64 image costs a media estimate, not 500k tokens, and
// neither its KV price nor its prefix blocks depend on the encoded byte count.
void multimodal_route_key() {
    constexpr std::size_t kImageBytes = std::size_t{2} << 20U;
    const std::string png_a = "data:image/png;base64," + base64_payload(kImageBytes, 1U);
    const std::string png_b = "data:image/png;base64," + base64_payload(kImageBytes, 2U);
    RouteKeyStorage sa, sa2, sb, st, sr, sn;
    const auto ra = route_request_from_http("/v1/chat/completions", "", image_chat("describe", png_a), sa);
    require(ra.media_parts == 1U, "one inline image is one media part");
    require(ra.prompt_bytes.size() < 512U, "the routing key holds a digest, not the encoded image");
    require(ra.prompt_bytes.find("strix-media:") != std::string_view::npos, "digest placeholder in the key");
    require(ra.prompt_bytes.find(png_a.substr(22U, 64U)) == std::string_view::npos, "no encoded image bytes in the key");
    require(ra.prompt_tokens == ra.prompt_bytes.size() / 4U + kRouteMediaTokenEstimate, "an image is priced as a media part");
    require(ra.prompt_tokens < 2048U && ra.estimated_tokens == ra.prompt_tokens + 256U,
        "a 2 MiB image does not become half a million prompt tokens");
    require(kImageBytes / 4U > 200U * ra.prompt_tokens, "the byte rule would have priced this request 200x higher");

    // Deterministic, and it keeps the identity of the image.
    const auto ra2 = route_request_from_http("/v1/chat/completions", "", image_chat("describe", png_a), sa2);
    const auto rb = route_request_from_http("/v1/chat/completions", "", image_chat("describe", png_b), sb);
    require(ra2.prompt_bytes == ra.prompt_bytes, "equal images give equal keys");
    require(rb.prompt_bytes != ra.prompt_bytes && rb.prompt_bytes.size() == ra.prompt_bytes.size(),
        "another image of the same size gives another key of the same length");
    require(rb.prompt_tokens == ra.prompt_tokens, "the estimate does not depend on the image content");

    // A follow-up turn of the same conversation still shares the leading bytes (prefix affinity through the image).
    const auto rt = route_request_from_http("/v1/chat/completions", "",
        image_chat("describe", png_a, R"(,{"role":"assistant","content":"a cat"},{"role":"user","content":"and now?"})"), st);
    require(rt.prompt_bytes.substr(0, ra.prompt_bytes.size() - 1U) == ra.prompt_bytes.substr(0, ra.prompt_bytes.size() - 1U),
        "the conversation prefix with an image is a byte prefix");

    // Other carriers: the Responses form, an Anthropic base64 source, a bare base64 string and a remote URL.
    const std::string bare = base64_payload(kImageBytes, 3U);
    const auto responses = route_request_from_http("/v1/responses", "",
        R"({"input":[{"role":"user","content":[{"type":"input_image","image_url":")" + png_a + R"("}]}]})", sr);
    require(responses.media_parts == 1U && responses.prompt_tokens < 2048U, "responses input_image");
    const auto anthropic = route_request_from_http("/v1/messages", "",
        R"({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" +
            bare + R"("}}]}]})", sr);
    require(anthropic.media_parts == 1U && anthropic.prompt_tokens < 2048U, "anthropic base64 source");
    const auto audio = route_request_from_http("/v1/chat/completions", "",
        R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")" + bare + R"(","format":"wav"}}]}]})", sr);
    require(audio.media_parts == 1U && audio.prompt_tokens < 2048U, "a bare base64 payload");
    const auto remote = route_request_from_http("/v1/chat/completions", "",
        image_chat("describe", "https://example.invalid/cat.png"), sr);
    require(remote.media_parts == 1U && remote.prompt_bytes.find("example.invalid") != std::string_view::npos
        && remote.prompt_tokens == remote.prompt_bytes.size() / 4U + kRouteMediaTokenEstimate, "a remote image is one media part");
    const auto two = route_request_from_http("/v1/chat/completions", "",
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":")" + png_a +
            R"("}},{"type":"image_url","image_url":{"url":")" + png_b + R"("}}]}]})", sr);
    require(two.media_parts == 2U && two.prompt_tokens == two.prompt_bytes.size() / 4U + 2U * kRouteMediaTokenEstimate,
        "two images are two media parts");

    // Text requests keep the bytes they had, also through the media-aware writer (a long body, and the word base64).
    const std::string long_text(8192U, 'x');
    const std::string text_body = R"({"messages":[{"role":"user","content":"base64 )" + long_text +
        R"(\né \"q\""},{"role":"user","content":[{"type":"text","text":"t","n":1.50,"b":true,"z":null}]}]})";
    const auto text = route_request_from_http("/v1/chat/completions", "", text_body, sn);
    require(text.media_parts == 0U && text.estimated_tokens == text.prompt_bytes.size() / 4U, "text keeps the byte rule");
    require(text.prompt_bytes == strix::serve::parse_json(text_body).find("messages")->dump(),
        "a text request keeps its canonical dump");

    // The prefix table: 100 text conversations are remembered, then image requests arrive. With the encoded image in
    // the key one request wrote 32,768 chain blocks into 4,096 slots; with the digest it writes a handful.
    ReplicaRouter router(2, 4096, 64);
    std::vector<ReplicaState> states{replica(0), replica(0)};
    std::vector<std::string> texts;
    std::vector<std::size_t> placed;
    for (std::size_t i = 0; i < 100U; ++i) {
        texts.push_back(prompt(static_cast<char>('a' + i % 26U), 4, static_cast<char>('A' + i / 26U), 8) + std::to_string(i));
        const auto r = request(texts.back());
        placed.push_back(router.place(r, states));
        require(placed.back() != kNoReplica, "text request placed");
        router.finished(placed.back(), r);
    }
    std::size_t before = 0;
    for (std::size_t i = 0; i < texts.size(); ++i) before += router.matching_blocks(texts[i], placed[i]) != 0U ? 1U : 0U;
    require(before >= 95U, "the text chains are in the table");
    RouteKeyStorage si;
    for (std::uint32_t i = 0; i < 8U; ++i) {
        const auto image = route_request_from_http("/v1/chat/completions", "",
            image_chat("describe", "data:image/jpeg;base64," + base64_payload(kImageBytes, 10U + i)), si);
        require(image.prompt_bytes.size() / 64U <= 8U, "an image request writes a handful of chain blocks");
        const auto to = router.place(image, states);
        require(to != kNoReplica, "image request placed");
        router.finished(to, image);
    }
    std::size_t after = 0;
    for (std::size_t i = 0; i < texts.size(); ++i) after += router.matching_blocks(texts[i], placed[i]) != 0U ? 1U : 0U;
    require(after + 2U >= before, "image requests do not evict the prefix table");

    // The KV price follows the estimate: a worker with room for 4,096 rows takes the image request.
    ReplicaRouter kv_router(1);
    std::vector<ReplicaState> kv_states{replica(0)};
    kv_states[0].capacity.kv_bytes_free = 4096U * 1024U;
    auto priced = ra;
    priced.kv_bytes_required = priced.estimated_tokens * 1024U;  // the proxy's rows x kv_bytes_per_token
    require(kv_router.place(priced, kv_states) == 0U, "a 2 MiB image fits a 4,096-row KV budget");
}

void kv_reservation() {
    ReplicaRouter router(2);
    std::vector<ReplicaState> states{replica(0), replica(0)};
    states[0].capacity.kv_bytes_free = 64U;
    states[1].capacity.kv_bytes_free = 128U;
    const RouteRequest request{"", "", 0U, 80U};
    require(router.place(request, states) == 1U, "placement accounts for landing KV");
    require(router.place(request, states) == kNoReplica, "in-flight credit prevents stale capacity oversubscription");
    router.finished(1U, request);
    require(router.place(request, states) == 1U, "release permits retry");
    router.finished(1U, request);
    states[1].capacity.kv_bytes_free.reset();
    require(router.place(request, states) == kNoReplica, "unknown capacity cannot commit a landing credit");
}

// ---- Work-aware policy (ReplicaRouterOptions): dual-phase ledgers, live estimators, guard, slot cap, queue ----

// Every opt-in policy on, with a declared cohort term, and the estimators taken verbatim (no warm-up, no aging) so
// the arithmetic cases below see every sample. estimator_recovery() covers the two estimator defaults.
ReplicaRouterOptions smart(std::size_t block_bytes = 64) {
    ReplicaRouterOptions options;
    options.affinity_entries = 1024;
    options.block_bytes = block_bytes;
    options.work = WorkPolicy::priced;
    options.idle_peer_guard = true;
    options.slot_cap = true;
    options.cohort_dilation = 0.045;
    options.estimator_warmup_samples = 0;
    options.estimator_stale_placements = 0;
    return options;
}

ReplicaState worker(std::uint64_t slots, std::uint64_t busy = 0) {
    ReplicaState s;
    s.capacity.slots_total = slots;
    s.capacity.slots_busy = busy;
    s.healthy = true;
    s.routed_at_probe = 0;
    return s;
}

// prompt_bytes / 4 prompt tokens and `output` requested tokens, as route_request_from_http prices a request.
RouteRequest job(std::string_view prompt_bytes, std::uint64_t output = 256, std::string_view session = {}) {
    RouteRequest r;
    r.session_key = session;
    r.prompt_bytes = prompt_bytes;
    r.prompt_tokens = prompt_bytes.size() / 4;
    r.estimated_tokens = r.prompt_tokens + output;
    return r;
}

bool near(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

void dual_phase_ledger() {
    ReplicaRouter router(2, smart());
    std::vector<ReplicaState> states{worker(16), worker(16)};
    const std::string text(32000, 'q');
    const auto request = job(text);   // 8000 prompt tokens
    require(router.place(request, states) == 0, "first placement");
    require(router.prefill_tokens_inflight(0) == 8000 && router.decode_slots_inflight(0) == 1,
        "placement enters both ledgers: its prompt in prefill, one decode slot");
    router.first_token(0, request, 2000.0);
    require(router.prefill_tokens_inflight(0) == 0 && router.decode_slots_inflight(0) == 1,
        "the first output moves the request from prefill to decode");
    require(near(router.ewma_prefill_ms_per_ktok(0), 250.0), "time to first token per 1000 prompt tokens");
    router.first_token(0, request, 0.0);
    require(router.prefill_tokens_inflight(0) == 0, "a repeated transition never underflows the ledger");
    router.finished(0, request, {true, 990.0, 100});
    require(router.decode_slots_inflight(0) == 0 && near(router.ewma_ms_per_token(0), 10.0),
        "completion frees the slot and records first-to-last output over tokens - 1");

    // alpha = 0.15: 10 + 0.15 * (20 - 10).
    require(router.place(request, states, 2U) == 0, "excluded peer");
    router.first_token(0, request, 4000.0);
    router.finished(0, request, {true, 1980.0, 100});
    require(near(router.ewma_ms_per_token(0), 11.5) && near(router.ewma_prefill_ms_per_ktok(0), 250.0 + 0.15 * 250.0),
        "both estimators are exponential averages of their samples");

    // A request that ends before any output (refused, failed, cancelled) leaves no prefill behind and no sample.
    require(router.place(request, states, 2U) == 0, "third placement");
    router.finished(0, request);
    require(router.prefill_tokens_inflight(0) == 0 && router.decode_slots_inflight(0) == 0 &&
            near(router.ewma_ms_per_token(0), 11.5), "an unanswered request returns its prompt and gives no sample");
    router.finished(0, request, {true, 5.0, 1});
    router.finished(1, request, {true, 0.0, 50});
    require(near(router.ewma_ms_per_token(0), 11.5) && router.ewma_ms_per_token(1) == 0.0,
        "one output, a zero span or an unplaced replica is not a sample");

    // A short prompt is priced at the quarter-kilotoken floor, so one slow tiny request cannot dominate.
    const auto tiny = job("tiny");
    require(router.place(tiny, states, 1U) == 1, "tiny request");
    router.first_token(1, tiny, 50.0);
    require(near(router.ewma_prefill_ms_per_ktok(1), 200.0), "prefill sample floor of 250 tokens");
    router.finished(1, tiny, {true, 0.0, 0});

    router.forget(0);
    require(router.ewma_ms_per_token(0) == 0.0 && router.ewma_prefill_ms_per_ktok(0) == 0.0,
        "a replaced worker starts unmeasured");
}

void burst_alternates() {
    // The incumbent rule lets request 2 of a shared-prefix burst join request 1 while the peer is idle.
    const auto shared = prompt('S', 8, 'S', 8);
    {
        ReplicaRouter counting(2, 1024, 64);
        std::vector<ReplicaState> states{replica(0), replica(0)};
        require(counting.place(request(shared), states) == 0 && counting.place(request(shared), states) == 0,
            "counting policy: 2-vs-0 on a shared prefix (the defect the guard removes)");
    }
    ReplicaRouter router(2, smart());
    std::vector<ReplicaState> states{worker(16), worker(16)};
    std::array<std::size_t, 2> on{};
    std::vector<std::size_t> placed;
    for (std::size_t i = 0; i < 32; ++i) {
        const auto r = router.place(job(shared), states);
        require(r < 2, "burst request placed");
        placed.push_back(r);
        ++on[r];
        const auto gap = on[0] > on[1] ? on[0] - on[1] : on[1] - on[0];
        require(gap <= 1, "a shared-prefix burst never leaves one replica two requests ahead (1-vs-1 ... 16-vs-16)");
    }
    require(on[0] == 16 && on[1] == 16, "C32 burst fills both replicas to their caps");
    require(router.place(job(shared), states) == kNoReplica && router.last_reason() == RouteReason::saturated,
        "request 33 is not pushed past slots_total: it waits");
    for (const auto r : placed) router.finished(r, job(shared));

    // The same burst with every earlier request already decoding (prefix cached on both): still alternating.
    on = {};
    for (std::size_t i = 0; i < 8; ++i) {
        const auto r = router.place(job(shared), states);
        router.first_token(r, job(shared), 10.0);
        ++on[r];
        const auto gap = on[0] > on[1] ? on[0] - on[1] : on[1] - on[0];
        require(gap <= 1, "decoding requests keep the burst balanced");
    }
}

void idle_peer_guard() {
    auto options = smart(1024);
    ReplicaRouter router(2, options);
    std::vector<ReplicaState> states{worker(16), worker(16)};
    // 33 blocks of 1024 bytes: 32 shared (8192 prompt tokens matched), the last one differs.
    const auto conversation = [](char tail) { return std::string(32 * 1024, 'c') + std::string(1024, tail); };
    const std::string first = conversation('1'), second = conversation('2'), third = conversation('3');
    require(router.place(job(first), states) == 0, "conversation starts on replica 0");

    // Replica 0 is still prefilling that prompt: nothing is cached yet, the idle peer is cheaper.
    require(router.place(job(second), states) == 1 && router.last_reason() == RouteReason::load,
        "a long prefix does not hold a request behind an unfinished prefill while the peer is idle");
    router.finished(1, job(second));
    router.forget(1);   // replica 1 restarted: it holds no prefix again

    // Replica 0 now decodes (prefix cached) and replica 1 is idle: 8192 matched tokens keep the request.
    router.first_token(0, job(first), 0.0);
    require(router.place(job(third), states) == 0 && router.last_reason() == RouteReason::prefix,
        "a long cached prefix on a decoding replica beats an idle peer");
    router.finished(0, job(third));

    // A short conversation (512 of its 768 prompt tokens cached) on a decoding replica stays warm too: the busy
    // replica prefills 256 tokens, the idle one all 768. No fixed token count decides this any more.
    const std::string small_a = std::string(2 * 1024, 's') + std::string(1024, 'a');
    const std::string small_b = std::string(2 * 1024, 's') + std::string(1024, 'b');
    {
        ReplicaRouter warm(2, options);
        require(warm.place(job(small_a), states) == 0, "short conversation starts on replica 0");
        // Still prefilling: its prompt is not cached yet, the idle peer takes the next request of the burst.
        require(warm.place(job(small_b), states) == 1 && warm.last_reason() == RouteReason::load,
            "a short shared prefix behind an unfinished prefill goes to the idle peer (no 2-vs-0)");
        warm.finished(1, job(small_b));
        warm.forget(1);
        warm.first_token(0, job(small_a), 0.0);
        require(warm.place(job(small_b), states) == 0 && warm.last_reason() == RouteReason::prefix,
            "a short cached conversation is not thrown away for an idle peer");
    }
    // A prefix that is a small part of the prompt (a shared system prompt: 2 of 20 blocks) saves little: idle peer.
    {
        const std::string system_a = std::string(2 * 1024, 's') + std::string(18 * 1024, 'a');
        const std::string system_b = std::string(2 * 1024, 's') + std::string(18 * 1024, 'b');
        ReplicaRouter shared(2, options);
        require(shared.place(job(system_a), states) == 0, "first request with the shared system prompt");
        shared.first_token(0, job(system_a), 0.0);
        require(shared.place(job(system_b), states) == 1 && shared.last_reason() == RouteReason::load,
            "a short shared system prompt is not worth a 2-vs-0 split");
    }
    // A deployment may still state a minimum (--guard-min-prefix-tokens): below it the idle peer takes the request.
    auto floor = options;
    floor.guard_min_prefix_tokens = 4096;
    ReplicaRouter second_router(2, floor);
    require(second_router.place(job(small_a), states) == 0, "short conversation starts on replica 0");
    second_router.first_token(0, job(small_a), 0.0);
    require(second_router.place(job(small_b), states) == 1 && second_router.last_reason() == RouteReason::load,
        "below a stated prefix minimum the idle peer takes the request");
    // With both busy the guard is silent and the ordinary affinity rule applies again.
    require(second_router.place(job(small_b), states) == 1 && second_router.last_reason() == RouteReason::prefix,
        "no idle peer: prefix affinity as before");

    // A warm 30k-token conversation with max_tokens 8192, at speeds where decode dominates the request (prefill
    // 0.5 ms per token, decode 20 ms per token: 15 s of prefill against 164 s of decode). Replica 0 holds the
    // conversation and decodes another request; replica 1 is idle. The decode is paid on either replica, so only
    // the prefill decides: the warm replica keeps the turn. Priced as a whole request the ratio was 0.96 and the
    // conversation moved to the idle peer on every turn, re-prefilling 30k tokens each time.
    for (const double dilation : {0.0, 0.045}) {
        auto priced = options;
        priced.cohort_dilation = dilation;
        ReplicaRouter long_router(2, priced);
        std::vector<ReplicaState> measured{worker(16), worker(16)};
        for (auto& state : measured) { state.ewma_prefill_ms_per_ktok = 500.0; state.ewma_ms_per_token = 20.0; }
        const std::string history(30000 * 4, 'h');
        const auto turn = [&](char tail) { return history + std::string(1024, tail); };
        const std::string turn1 = turn('1'), turn2 = turn('2'), turn3 = turn('3'), unrelated(8 * 1024, 'u');
        require(long_router.place(job(turn1, 8192), measured) == 0, "the conversation starts on replica 0");
        long_router.first_token(0, job(turn1, 8192));
        long_router.finished(0, job(turn1, 8192));
        require(long_router.place(job(unrelated, 8192), measured, 0b10) == 0, "another request decodes on replica 0");
        long_router.first_token(0, job(unrelated, 8192));
        require(long_router.place(job(turn2, 8192), measured) == 0 && long_router.last_reason() == RouteReason::prefix,
            "a warm conversation with a large max_tokens stays on its replica despite an idle peer");
        long_router.first_token(0, job(turn2, 8192));
        long_router.finished(0, job(unrelated, 8192));   // replica 0 now decodes the conversation's own last turn
        require(long_router.place(job(turn3, 8192), measured) == 0 && long_router.last_reason() == RouteReason::prefix,
            "and so does its next turn");
        require(long_router.matching_blocks(turn3, 1) == 0, "the idle peer never re-prefilled the conversation");
    }
    // What differs still decides: a holder whose decode is much slower than the idle peer's loses the turn.
    {
        ReplicaRouter slow(2, options);
        std::vector<ReplicaState> measured{worker(16), worker(16)};
        measured[0].ewma_prefill_ms_per_ktok = measured[1].ewma_prefill_ms_per_ktok = 500.0;
        measured[0].ewma_ms_per_token = 40.0;
        measured[1].ewma_ms_per_token = 20.0;
        const std::string history(8 * 1024, 'h');
        const std::string turn1 = history + std::string(1024, '1'), turn2 = history + std::string(1024, '2');
        require(slow.place(job(turn1, 8192), measured, 0b10) == 0, "the conversation starts on the slow replica");
        slow.first_token(0, job(turn1, 8192));
        require(slow.place(job(turn2, 8192), measured) == 1 && slow.last_reason() == RouteReason::load,
            "a cached prompt does not hold a long generation on a replica that decodes at half the speed");
    }

    // Guard off: the incumbent choice (affinity to the busy holder).
    options.idle_peer_guard = false;
    ReplicaRouter unguarded(2, options);
    require(unguarded.place(job(small_a), states) == 0, "unguarded start");
    unguarded.first_token(0, job(small_a), 0.0);
    require(unguarded.place(job(small_b), states) == 0 && unguarded.last_reason() == RouteReason::prefix,
        "the guard has its own switch");

    // The counting policy takes the guard as an option too. It sees no phase and prices nothing, so a matched
    // prefix minimum is its whole test: 16 blocks unless the deployment states one.
    options.work = WorkPolicy::count;
    options.idle_peer_guard = true;
    ReplicaRouter counted(2, options);
    require(counted.place(job(small_a), states) == 0 && counted.place(job(small_b), states) == 1,
        "guard with the counting policy: 2 matched blocks are below its 16-block minimum");
    ReplicaRouter counted_long(2, options);
    require(counted_long.place(job(first), states) == 0 && counted_long.place(job(third), states) == 0 &&
            counted_long.last_reason() == RouteReason::prefix, "32 matched blocks are above it");
    options.guard_min_prefix_tokens = 256;
    ReplicaRouter counted_low(2, options);
    require(counted_low.place(job(small_a), states) == 0 && counted_low.place(job(small_b), states) == 0,
        "a stated minimum replaces the default of the counting policy");
}

void slot_cap() {
    ReplicaRouter router(2, smart());
    std::vector<ReplicaState> states{worker(2), worker(2)};
    const auto request = job("x", 64, "conversation");
    const auto other = job("y", 64);
    require(router.place(request, states) == 0, "session lands on replica 0");
    require(router.place(other, states) == 1 && router.place(other, states) == 0 && router.place(other, states) == 1,
        "four requests fill 2 + 2 slots");
    require(router.place(other, states) == kNoReplica && router.last_reason() == RouteReason::saturated,
        "a fifth request is never placed above slots_total");
    router.finished(1, other);
    require(router.place(request, states) == kNoReplica && router.last_reason() == RouteReason::saturated,
        "a session whose replica is full waits for that replica");
    require(router.place(other, states) == 1, "the freed slot is placeable at once");
    router.finished(0, other);
    require(router.place(request, states) == 0 && router.last_reason() == RouteReason::session, "session resumes on its replica");

    // Work the router did not place (reported by the worker) counts against the cap too.
    ReplicaRouter fresh(2, smart());
    states = {worker(2, 2), worker(2, 1)};
    require(fresh.place(other, states) == 1 && fresh.place(other, states) == kNoReplica &&
            fresh.last_reason() == RouteReason::saturated, "externally busy slots are not overbooked");
    // Nothing healthy is not saturation: there is nothing to wait for.
    states[0].healthy = states[1].healthy = false;
    require(fresh.place(other, states) == kNoReplica && fresh.last_reason() == RouteReason::none, "no healthy replica");
    // A replica that just refused the connection is not waited for either.
    states = {worker(2, 2), worker(2)};
    require(fresh.place(other, states, 2U) == kNoReplica && fresh.last_reason() == RouteReason::saturated,
        "the remaining replica is full");
    states = {worker(2), worker(2)};
    states[0].healthy = false;
    require(fresh.place(other, states, 2U) == kNoReplica && fresh.last_reason() == RouteReason::none,
        "an excluded replica is not capacity");

    // KV held by this router's own placements frees with them: wait. KV the worker does not have: refuse.
    ReplicaRouter kv(1, smart());
    std::vector<ReplicaState> one{worker(4)};
    one[0].capacity.kv_bytes_free = 100;
    auto landing = other;
    landing.kv_bytes_required = 80;
    require(kv.place(landing, one) == 0 && kv.place(landing, one) == kNoReplica &&
            kv.last_reason() == RouteReason::saturated, "KV reserved by an in-flight request is waited for");
    landing.kv_bytes_required = 200;
    require(kv.place(landing, one) == kNoReplica && kv.last_reason() == RouteReason::none,
        "a request larger than the worker's free KV is refused, not queued");

    auto uncapped = smart();
    uncapped.slot_cap = false;
    ReplicaRouter open(2, uncapped);
    states = {worker(1), worker(1)};
    for (int i = 0; i < 6; ++i) require(open.place(other, states) != kNoReplica, "slot cap off: the previous behaviour");
}

void kv_bucket_tie() {
    auto options = smart();
    options.prefer_capacity = true;
    const auto request = job("k", 64);
    // A few bytes of difference between two status reads sit in one 5 % bucket: round robin, not a funnel.
    ReplicaRouter router(2, options);
    std::vector<ReplicaState> states{worker(8), worker(8)};
    states[0].capacity.kv_bytes_free = 1000;
    states[1].capacity.kv_bytes_free = 1010;
    states[0].kv_bytes_total = states[1].kv_bytes_total = 2000;
    std::array<int, 2> on{};
    for (int i = 0; i < 6; ++i) {
        const auto r = router.place(request, states);
        ++on[r];
        router.finished(r, request);
    }
    require(on[0] == 3 && on[1] == 3, "sequential requests alternate inside one KV bucket");
    // A real difference decides.
    states[1].capacity.kv_bytes_free = 1500;
    for (int i = 0; i < 4; ++i) {
        require(router.place(request, states) == 1, "a higher KV bucket wins the tie");
        router.finished(1, request);
    }
    // Unpublished totals: the largest free amount is the reference.
    states[0].kv_bytes_total = states[1].kv_bytes_total = 0;
    require(router.place(request, states) == 1, "bucket against the largest free amount");
    router.finished(1, request);
    // One worker does not publish KV: only the slot count separates them.
    states[1].capacity.kv_bytes_free.reset();
    states[0].capacity.slots_total = 9;
    require(router.place(request, states) == 0, "unknown KV falls back to slots");
}

// A closed loop of 8 clients on two nodes whose aggregate token rate is fixed (a full cohort); rank 0 runs 20 %
// slower. The router sees only what the front end reports: first output and completion times.
void speed_asymmetry() {
    ReplicaRouter router(2, smart());
    const std::vector<ReplicaState> states{worker(16), worker(16)};
    const std::array<double, 2> ms_per_token{1.25, 1.0};
    constexpr std::uint64_t kTokens = 64;
    const std::string text(1024, 'p');
    const auto request = job(text, kTokens);
    struct Running { std::size_t replica; double left, began; };
    std::vector<Running> running;
    std::array<std::size_t, 2> count{}, late{};
    std::size_t started = 0;
    double now = 0.0;
    const auto start = [&] {
        const auto r = router.place(request, states);
        require(r < 2, "closed loop placement");
        router.first_token(r, request, 256.0 * 0.25 * ms_per_token[r]);
        running.push_back({r, static_cast<double>(kTokens), now});
        ++count[r];
        if (started++ >= 32) ++late[r];
    };
    for (int i = 0; i < 8; ++i) start();
    while (started < 432) {
        now += 0.25;
        std::array<std::size_t, 2> active{};
        for (const auto& j : running) ++active[j.replica];
        std::size_t done = 0;
        for (std::size_t i = 0; i < running.size();) {
            auto& j = running[i];
            j.left -= 0.25 / (ms_per_token[j.replica] * static_cast<double>(active[j.replica]));
            if (j.left > 0.0) { ++i; continue; }
            router.finished(j.replica, request, {true, now - j.began, kTokens});
            running[i] = running.back();
            running.pop_back();
            ++done;
        }
        for (; done; --done) start();
    }
    const double fast_share = static_cast<double>(late[1]) / static_cast<double>(late[0] + late[1]);
    require(router.ewma_ms_per_token(0) > 0.0 && router.ewma_ms_per_token(1) > 0.0, "both estimators are live");
    if (!(fast_share > 0.51 && fast_share < 0.62))
        throw std::runtime_error("after 32 requests the faster node should take about 56 % of the traffic, took " +
                                 std::to_string(fast_share));
    require(count[0] + count[1] == started, "every request was placed");
    if (std::getenv("STRIX_ROUTER_TEST_VERBOSE"))
        std::cout << "speed asymmetry: fast share " << fast_share << " after warm-up" << std::endl;
}

// R1 of the review: one bad sample must not keep a replica out of rotation.
void estimator_recovery() {
    const std::vector<ReplicaState> states{worker(16), worker(16)};
    const auto request = job(std::string(40, 'e'), 64);   // 10 prompt tokens, no full prefix block
    // One request at a time on two equal replicas (true speed: 100 ms to the first token, 10 ms per token).
    const auto serve = [&](ReplicaRouter& router, std::size_t count, std::array<std::size_t, 2>& on) {
        std::size_t first_on_0 = kNoReplica;
        for (std::size_t i = 0; i < count; ++i) {
            const auto r = router.place(request, states);
            require(r < 2, "closed loop placement");
            if (r == 0 && first_on_0 == kNoReplica) first_on_0 = i;
            ++on[r];
            router.first_token(r, request, 100.0);
            router.finished(r, request, {true, 630.0, 64});
        }
        return first_on_0;
    };
    const auto poison = [&](ReplicaRouter& router) {
        // Replica 0 answers one request ten times slower than it really is (a cold start, a page-cache miss).
        require(router.place(request, states, 2U) == 0, "the outlier request runs on replica 0");
        router.first_token(0, request, 1000.0);
        router.finished(0, request, {true, 6300.0, 64});
        require(router.place(request, states, 1U) == 1, "replica 1 is measured at its real speed");
        router.first_token(1, request, 100.0);
        router.finished(1, request, {true, 630.0, 64});
        require(near(router.ewma_ms_per_token(0), 100.0) && near(router.ewma_ms_per_token(1), 10.0), "a 10x outlier");
    };

    // The default aging (estimator_stale_placements = 32): replica 0 is retried within 32 placements, its next
    // sample replaces the outlier, and the traffic is even again.
    auto options = smart();
    options.estimator_stale_placements = ReplicaRouterOptions{}.estimator_stale_placements;
    require(options.estimator_stale_placements == 32U, "the documented default");
    {
        ReplicaRouter router(2, options);
        poison(router);
        std::array<std::size_t, 2> early{}, late{};
        const auto first_on_0 = serve(router, 40, early);
        if (first_on_0 == kNoReplica || first_on_0 > 32)
            throw std::runtime_error("a replica with one bad sample was not retried within 32 placements (first at " +
                                     std::to_string(first_on_0) + ")");
        require(near(router.ewma_ms_per_token(0), 10.0) && near(router.ewma_prefill_ms_per_ktok(0), 400.0),
            "the sample of the retry replaces the stale estimate");
        (void)serve(router, 40, late);
        if (late[0] < 16 || late[0] > 24)
            throw std::runtime_error("after the retry the traffic should be even again, replica 0 took " +
                                     std::to_string(late[0]) + " of 40");
    }
    // A replica that really is slower is still avoided: it is retried once per window, not preferred.
    {
        ReplicaRouter router(2, options);
        poison(router);
        std::array<std::size_t, 2> on{};
        for (std::size_t i = 0; i < 200; ++i) {
            const auto r = router.place(request, states);
            ++on[r];
            router.first_token(r, request, r == 0 ? 1000.0 : 100.0);
            router.finished(r, request, {true, r == 0 ? 6300.0 : 630.0, 64});
        }
        if (on[0] < 4 || on[0] > 8)
            throw std::runtime_error("a truly slow replica should be retried about once in 33 placements, took " +
                                     std::to_string(on[0]) + " of 200");
    }
    // Aging off (0): the estimate is kept as measured; this is the behaviour the default removes.
    {
        options.estimator_stale_placements = 0;
        ReplicaRouter router(2, options);
        poison(router);
        std::array<std::size_t, 2> on{};
        require(serve(router, 80, on) == kNoReplica && on[1] == 80, "without aging one bad sample pins the replica out");
    }
    // An estimate does not age while its replica is working: only a replica that is passed over while idle does.
    {
        options.estimator_stale_placements = 4;
        ReplicaRouter router(2, options);
        poison(router);
        require(router.place(request, states, 2U) == 0, "replica 0 holds a request");
        for (int i = 0; i < 16; ++i) {
            require(router.place(request, states) == 1, "a busy replica's estimate stands");
            router.finished(1, request);
        }
        router.finished(0, request);
    }
    // Warm-up: the first sample of each estimator after construction and after forget() is discarded.
    {
        auto warm = smart();
        warm.estimator_warmup_samples = ReplicaRouterOptions{}.estimator_warmup_samples;
        require(warm.estimator_warmup_samples == 1U, "the documented default");
        ReplicaRouter router(2, warm);
        const auto once = [&](double ttft, double decode) {
            require(router.place(request, states, 2U) == 0, "warm-up placement");
            router.first_token(0, request, ttft);
            router.finished(0, request, {true, decode, 64});
        };
        once(5000.0, 63000.0);
        require(router.ewma_ms_per_token(0) == 0.0 && router.ewma_prefill_ms_per_ktok(0) == 0.0,
            "the first request after a load is not a speed");
        once(100.0, 630.0);
        require(near(router.ewma_ms_per_token(0), 10.0) && near(router.ewma_prefill_ms_per_ktok(0), 400.0),
            "the second sample is the first estimate");
        router.forget(0);
        once(5000.0, 63000.0);
        require(router.ewma_ms_per_token(0) == 0.0, "a replaced worker warms up again");
        once(100.0, 630.0);
        require(near(router.ewma_ms_per_token(0), 10.0), "and is measured from its second request");
    }
}

// R3 of the review: no device constant is compiled in. With the neutral cohort term (0) decoding requests are still
// spread: equal cost goes to the replica with fewer requests in flight.
void neutral_cohort_term() {
    const ReplicaRouterOptions defaults;
    require(defaults.cohort_dilation == 0.0 && defaults.work == WorkPolicy::count && !defaults.idle_peer_guard &&
            !defaults.slot_cap, "defaults: the incumbent policy, no device constant");
    require(work_policy_name(WorkPolicy::count) == "count" && work_policy_name(WorkPolicy::tokens) == "tokens" &&
            work_policy_name(WorkPolicy::priced) == "priced", "policy names");
    auto options = smart();
    options.cohort_dilation = 0.0;
    ReplicaRouter router(2, options);
    const std::vector<ReplicaState> states{worker(16), worker(16)};
    const auto request = job(std::string(40, 'n'), 64);
    std::array<std::size_t, 2> on{};
    for (int i = 0; i < 8; ++i) {
        const auto r = router.place(request, states);
        router.first_token(r, request, 0.0);   // decoding: its prompt left the prefill ledger
        ++on[r];
        const auto gap = on[0] > on[1] ? on[0] - on[1] : on[1] - on[0];
        require(gap <= 1, "without a cohort term decoding requests still alternate");
    }
    // Three more decoders finish on replica 1: the next three requests go there.
    for (int i = 0; i < 3; ++i) router.finished(1, request, {true, 0.0, 0});
    for (int i = 0; i < 3; ++i) {
        require(router.place(request, states) == 1, "equal cost: the replica with fewer requests in flight");
        router.first_token(1, request, 0.0);
    }
    // A declared cohort term prices the same choice.
    options.cohort_dilation = 0.2;
    ReplicaRouter declared(2, options);
    require(declared.place(request, states) == 0, "declared term: first");
    declared.first_token(0, request, 0.0);
    require(declared.place(request, states) == 1, "declared term: the emptier cohort is cheaper");
    auto bad = smart();
    bad.cohort_dilation = -0.1;
    bool refused = false;
    try { ReplicaRouter invalid(2, bad); } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a negative cohort term is refused");
}

// P2 of the review: a request that holds no slot is outside the cap, the KV credit and every ledger.
void control_requests() {
    ReplicaRouter router(2, smart());
    std::vector<ReplicaState> states{worker(1), worker(1)};
    const auto generation = job("g", 64, "conversation");
    const auto other = job("h", 64);
    require(router.place(generation, states) == 0 && router.place(other, states) == 1, "both slots taken");
    require(router.place(other, states) == kNoReplica && router.last_reason() == RouteReason::saturated,
        "a generation waits");
    auto control = job("", 0);
    control.holds_slot = false;
    const std::array<std::uint64_t, 2> prefilling{router.prefill_tokens_inflight(0), router.prefill_tokens_inflight(1)};
    const auto placed = router.place(control, states);
    require(placed < 2 && router.last_reason() == RouteReason::load, "a control request is placed on a full replica");
    require(router.inflight(0) == 1 && router.inflight(1) == 1 && router.prefill_tokens_inflight(0) == prefilling[0] &&
            router.prefill_tokens_inflight(1) == prefilling[1], "it enters no ledger");
    router.first_token(placed, control, 5.0);
    router.finished(placed, control, {true, 100.0, 50});
    require(router.inflight(0) == 1 && router.inflight(1) == 1 && router.ewma_ms_per_token(placed) == 0.0 &&
            router.ewma_prefill_ms_per_ktok(placed) == 0.0, "its completion releases nothing and is not a sample");
    // A session command follows its session to the holder, full or not.
    auto command = job("", 0, "conversation");
    command.holds_slot = false;
    require(router.place(command, states) == 0 && router.last_reason() == RouteReason::session,
        "a session command reaches the replica that holds the session");
    router.finished(0, command);
    // It reserves no KV either.
    std::vector<ReplicaState> one{worker(4)};
    one[0].capacity.kv_bytes_free = 100;
    ReplicaRouter kv(1, smart());
    control.kv_bytes_required = 500;
    require(kv.place(control, one) == 0, "a control request is not refused for KV");
    auto landing = other;
    landing.kv_bytes_required = 80;
    require(kv.place(landing, one) == 0, "and it reserved none");
    // Unhealthy replicas are still never chosen.
    states[0].healthy = states[1].healthy = false;
    require(router.place(control, states) == kNoReplica && router.last_reason() == RouteReason::none,
        "no healthy replica: a control request is not placed");
}

// R2 of the review: a very long prompt is overtaken only for a bounded part of its timeout.
void queue_bounds_overtaking() {
    using Try = AdmissionQueue::Try;
    using Result = AdmissionQueue::Result;
    using namespace std::chrono_literals;
    const auto never = [] { return false; };
    for (const bool bounded : {true, false}) {
        // 8 tokens per ms. Bounded: the long prompt waits with a 1.2 s timeout, so short prompts overtake it for at
        // most 0.6 s. The other arm shows the starvation the bound removes: with a timeout of 80 s the head start
        // of a short prompt covers 300000 tokens / 8 = 37.5 s, far longer than this run.
        AdmissionQueue queue(8.0);
        std::atomic<int> slots{0};
        std::atomic<bool> stop{false}, long_admitted{false};
        std::atomic<int> shorts_admitted{0};
        const auto take = [&] {
            int have = slots.load();
            while (have > 0 && !slots.compare_exchange_weak(have, have - 1)) {}
            return have > 0 ? Try::placed : Try::saturated;
        };
        std::vector<std::thread> shorts;
        for (int i = 0; i < 3; ++i)
            shorts.emplace_back([&] {
                while (!stop.load())
                    if (queue.wait(10, 64, 30s, take, [&] { return stop.load(); }, 2ms) == Result::admitted) ++shorts_admitted;
            });
        while (queue.queued() != 3) std::this_thread::sleep_for(1ms);
        // One slot every 5 ms: never enough for the three short clients, which come straight back.
        std::thread server([&] {
            while (!stop.load()) {
                std::this_thread::sleep_for(5ms);
                slots = 1;
                queue.wake();
            }
        });
        const auto began = std::chrono::steady_clock::now();
        Result long_result{};
        std::thread long_prompt([&] {
            long_result = queue.wait(300000, 64, bounded ? 1200ms : 80000ms,
                [&] { const auto got = take(); if (got == Try::placed) long_admitted = true; return got; },
                [&] { return stop.load(); }, 2ms);
        });
        if (bounded) {
            long_prompt.join();
            const auto waited = std::chrono::steady_clock::now() - began;
            stop = true;
            if (long_result != Result::admitted)
                throw std::runtime_error("a 300000-token prompt starved behind short prompts until its timeout");
            require(waited < 1200ms && shorts_admitted > 0, "admitted inside its timeout while short prompts kept arriving");
        } else {
            std::this_thread::sleep_for(900ms);
            const bool starved = !long_admitted.load();
            stop = true;
            long_prompt.join();
            require(starved && long_result == Result::cancelled && shorts_admitted > 50,
                "without the bound the long prompt is overtaken for tokens / aging milliseconds");
        }
        server.join();
        for (auto& t : shorts) t.join();
        require(queue.queued() == 0, "every waiter left");
    }
    // Aging 0 is plain shortest-first (no bound: a stated choice); a zero timeout never waits.
    AdmissionQueue plain(0.0);
    require(plain.wait(10, 4, 0ms, [] { return Try::saturated; }, never) == Result::timeout, "zero timeout");
}

// P4 of the review, at the queue: a slot that frees while a later waiter is in the middle of its try belongs to the
// first waiter in order. The caller's lock orders capacity changes (with wake()) against placements.
void queue_turn_order() {
    using Try = AdmissionQueue::Try;
    using Result = AdmissionQueue::Result;
    using namespace std::chrono_literals;
    const auto never = [] { return false; };
    AdmissionQueue queue;
    std::mutex capacity;   // the caller's lock
    int slots = 0;
    std::vector<char> order;
    std::atomic<bool> late_trying{false}, gate{false};
    std::atomic<int> stale_turns{0};
    const auto take = [&](char name, std::uint64_t turn) {
        const std::lock_guard lock(capacity);
        if (!queue.current(turn)) { ++stale_turns; return Try::stale; }
        if (slots == 0) return Try::saturated;
        --slots;
        order.push_back(name);
        return Try::placed;
    };
    const auto free_slot = [&] {
        const std::lock_guard lock(capacity);
        ++slots;
        queue.wake();
    };
    Result early_result{}, late_result{};
    std::thread early([&] {
        early_result = queue.wait(100, 8, 20s, [&](std::uint64_t turn) { return take('E', turn); }, never, 2ms);
    });
    while (queue.queued() != 1) std::this_thread::sleep_for(1ms);
    std::this_thread::sleep_for(20ms);   // E has tried and waits for a completion
    std::thread late([&] {
        bool first = true;
        late_result = queue.wait(100, 8, 20s, [&](std::uint64_t turn) {
            if (first) {
                // L is in the middle of its try (it has not reached the caller's lock) when a slot frees.
                first = false;
                late_trying = true;
                while (!gate.load()) std::this_thread::sleep_for(1ms);
            }
            return take('L', turn);
        }, never, 2ms);
    });
    while (!late_trying.load()) std::this_thread::sleep_for(1ms);
    free_slot();
    gate = true;
    early.join();
    require(early_result == Result::admitted && stale_turns == 1, "the try that straddled the wake gave its turn back");
    {
        const std::lock_guard lock(capacity);
        require(order == std::vector<char>{'E'} && slots == 0, "the freed slot went to the first waiter in order");
    }
    require(queue.queued() == 1, "the later waiter still waits");
    free_slot();
    late.join();
    const std::lock_guard lock(capacity);
    require(late_result == Result::admitted && order == (std::vector<char>{'E', 'L'}), "and is admitted by the next slot");
}

// R4 of the review: an exception out of cancelled() or attempt() leaves no waiter behind.
void queue_exception_safety() {
    using Try = AdmissionQueue::Try;
    using Result = AdmissionQueue::Result;
    using namespace std::chrono_literals;
    AdmissionQueue queue;
    const auto throws = [&](auto&& attempt, auto&& cancelled) {
        try { (void)queue.wait(10, 4, 10s, attempt, cancelled, 2ms); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    require(throws([] { return Try::saturated; }, []() -> bool { throw std::runtime_error("client probe failed"); }),
        "an exception of cancelled() propagates");
    require(queue.queued() == 0, "and its waiter is gone");
    require(throws([]() -> Try { throw std::runtime_error("placement failed"); }, [] { return false; }),
        "an exception of attempt() propagates");
    require(queue.queued() == 0, "and its waiter is gone");
    // The queue still works: nothing was left marked as attempting.
    require(queue.wait(10, 4, 1s, [] { return Try::placed; }, [] { return false; }) == Result::admitted,
        "the queue admits after both exceptions");
}

void admission_queue() {
    using Try = AdmissionQueue::Try;
    using Result = AdmissionQueue::Result;
    using namespace std::chrono_literals;
    const auto never = [] { return false; };
    {
        AdmissionQueue queue;
        int tries = 0;
        require(queue.wait(10, 0, 1s, [&] { ++tries; return Try::placed; }, never) == Result::full && tries == 0,
            "a full queue refuses without trying");
        require(queue.wait(10, 4, 1s, [&] { ++tries; return Try::placed; }, never) == Result::admitted && tries == 1,
            "free capacity admits at once");
        require(queue.wait(10, 4, 1s, [] { return Try::unplaceable; }, never) == Result::unplaceable,
            "nothing to wait for ends the wait");
        const auto began = std::chrono::steady_clock::now();
        require(queue.wait(10, 4, 60ms, [&] { ++tries; return Try::saturated; }, never, 5ms) == Result::timeout &&
                tries == 2 && std::chrono::steady_clock::now() - began >= 60ms, "the wait is bounded");
        std::atomic<bool> gone{false};
        std::thread leaver([&] { std::this_thread::sleep_for(30ms); gone = true; });
        require(queue.wait(10, 4, 10s, [] { return Try::saturated; }, [&] { return gone.load(); }, 5ms) == Result::cancelled,
            "a client that left stops waiting");
        leaver.join();
        require(queue.queued() == 0, "every exit leaves the queue");
    }
    // Order: fewest prompt tokens first; with strong aging, arrival order.
    for (const bool fifo : {false, true}) {
        AdmissionQueue queue(fifo ? 1e9 : 0.0);
        std::atomic<int> slots{0};
        std::mutex order_mutex;
        std::vector<char> order;
        const auto waiter = [&](char name, std::uint64_t tokens) {
            const auto result = queue.wait(tokens, 8, 20s, [&] {
                int have = slots.load();
                while (have > 0 && !slots.compare_exchange_weak(have, have - 1)) {}
                if (have <= 0) return Try::saturated;
                const std::lock_guard lock(order_mutex);
                order.push_back(name);
                return Try::placed;
            }, never, 5ms);
            require(result == Result::admitted, "queued request admitted");
        };
        std::thread long_prompt(waiter, 'L', 30000);
        while (queue.queued() != 1) std::this_thread::sleep_for(1ms);
        std::this_thread::sleep_for(5ms);
        std::thread short_prompt(waiter, 'S', 10);
        while (queue.queued() != 2) std::this_thread::sleep_for(1ms);
        std::this_thread::sleep_for(20ms);   // both have tried and wait for a completion
        slots = 1;
        queue.wake();
        while (queue.queued() != 1) std::this_thread::sleep_for(1ms);
        slots = 1;
        queue.wake();
        long_prompt.join();
        short_prompt.join();
        require(order == (fifo ? std::vector<char>{'L', 'S'} : std::vector<char>{'S', 'L'}),
            fifo ? "aging restores arrival order" : "shortest prompt first");
    }
    // A waiter that cannot use the freed slot (its session's replica is still full) passes its turn.
    {
        AdmissionQueue queue(0.0);
        std::atomic<bool> release_bound{false}, free_slot{false};
        Result bound_result{}, other_result{};
        std::thread bound([&] {
            bound_result = queue.wait(1, 8, 20s, [&] { return release_bound ? Try::placed : Try::saturated; }, never, 5ms);
        });
        while (queue.queued() != 1) std::this_thread::sleep_for(1ms);
        std::thread other([&] {
            other_result = queue.wait(1000, 8, 20s, [&] { return free_slot ? Try::placed : Try::saturated; }, never, 5ms);
        });
        while (queue.queued() != 2) std::this_thread::sleep_for(1ms);
        std::this_thread::sleep_for(20ms);
        free_slot = true;
        queue.wake();
        other.join();
        require(other_result == Result::admitted && queue.queued() == 1,
            "a request behind a blocked one is admitted by the same wake");
        release_bound = true;
        queue.wake();
        bound.join();
        require(bound_result == Result::admitted, "the blocked request is admitted when its replica frees");
    }
}

void published_capacity() {
    const auto status = replica_state_from_status(
        R"({"state":"ready","capacity":{"slots_total":16,"slots_busy":3,"kv_bytes_free":900,"queue_depth":0,)"
        R"("kv_bytes_per_token":11040,"kv_bytes_total":4096}})");
    require(status && status->kv_bytes_per_token == 11040 && status->kv_bytes_total == 4096,
        "worker-published KV layout is read from the status capacity");
    const auto legacy = replica_state_from_status(R"({"capacity":{"slots_total":2}})");
    require(legacy && legacy->kv_bytes_per_token == 0 && legacy->kv_bytes_total == 0, "unpublished stays unknown");
    RouteKeyStorage storage;
    const std::string body = R"({"messages":[{"role":"user","content":")" + std::string(400, 'm') + R"("}],"max_tokens":100})";
    const auto route = route_request_from_http("/v1/chat/completions", "", body, storage);
    require(route.prompt_tokens == storage.prompt.size() / 4 && route.prompt_tokens >= 100 &&
            route.estimated_tokens == route.prompt_tokens + 100, "a request is split into its prompt and its output");
    const auto image_request = [](std::size_t bytes) {
        return R"({"messages":[{"role":"user","content":[{"type":"text","text":"describe this image"},{"type":"image_url","image_url":{"url":"data:image/png;base64,)"
            + std::string(bytes, 'A') + R"("}}]}],"max_tokens":64})";
    };
    const auto small_image = route_request_from_http("/v1/chat/completions", "", image_request(4), storage).prompt_tokens;
    const auto large_image = route_request_from_http("/v1/chat/completions", "", image_request(2U << 20U), storage).prompt_tokens;
    // Integration of the media digest key with this check: the payload is a digest in the key (its decimal byte count
    // is the only size-dependent text) and each image is priced at kRouteMediaTokenEstimate.
    require(large_image >= small_image && large_image - small_image <= 2U && large_image < 1024U &&
            storage.prompt.size() < 4096U && storage.prompt.find("strix-media:") != std::string::npos,
            "image data is a digest in affinity keys and does not inflate text token estimates");
    const auto context_status = replica_state_from_status(R"({"context_tokens":4096,"capacity":{"slots_total":1}})");
    require(context_status && context_status->context_tokens == 4096U, "published context is read from status");
    RouteRequest huge;
    huge.estimated_tokens = 65536;
    huge.kv_bytes_per_token = 100;
    ReplicaState limit;
    limit.context_tokens = 4096;
    limit.kv_bytes_total = 819200;
    require(estimated_kv_bytes(huge, limit) == 409600U, "published context caps oversized generation credit");
    limit.context_tokens = 0;
    require(estimated_kv_bytes(huge, limit) == 819200U, "pool size caps credit when context is unknown");
    limit.kv_bytes_total = 0;
    require(estimated_kv_bytes(huge, limit) == 6553600U, "unknown limits retain the full credit");
    huge.estimated_tokens = UINT64_MAX;
    require(estimated_kv_bytes(huge, limit) == UINT64_MAX, "credit multiplication saturates on overflow");
    require(route_reason_name(RouteReason::saturated) == "saturated", "reason name");
}

void option_validation() {
    const auto refuses = [](ReplicaRouterOptions options, std::size_t replicas = 2) {
        try { ReplicaRouter router(replicas, options); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    auto bad = smart();
    bad.ewma_alpha = 0.0;
    require(refuses(bad), "alpha must be in (0, 1]");
    bad = smart(); bad.guard_cost_ratio = 0.0;
    require(refuses(bad), "guard ratio must be positive");
    bad = smart(); bad.default_generation_tokens = 0;
    require(refuses(bad), "output default must be positive");
    bad = smart(); bad.block_bytes = 0;
    require(refuses(bad) && refuses(smart(), 0) && refuses(smart(), 65) && !refuses(smart(), 64), "geometry limits");
}

void cohort_dilation_steers_from_heavy_decode() {
    const std::vector<ReplicaState> states{worker(64), worker(64)};
    const std::string prefill_bytes(2000, 'p');
    const std::string decode_bytes(16, 'd');
    const std::string short_bytes(400, 's');
    const auto prefill_job = job(prefill_bytes, 256);   // 500 prompt tokens
    const auto decode_job = job(decode_bytes, 256);      // 4 prompt tokens
    const auto short_req = job(short_bytes, 256);        // 100 prompt tokens

    // Before speed estimates diverge, cohort_dilation > 0 prevents piling a short prefill onto 30 active decoders.
    auto dilated = smart();
    dilated.cohort_dilation = 0.1;
    ReplicaRouter router(2, dilated);
    require(router.place(prefill_job, states, 2U) == 0, "replica 0 gets one 500-token prefill");
    for (int i = 0; i < 30; ++i) {
        require(router.place(decode_job, states, 1U) == 1, "replica 1 gets an active decoder");
        router.first_token(1, decode_job, 0.0);
    }
    require(router.place(short_req, states) == 0,
        "cohort_dilation steers a short prefill away from 30 active decoders");

    // Control: with cohort_dilation = 0 and no measured speeds, the 30-decoder replica looks cheaper.
    auto neutral = dilated;
    neutral.cohort_dilation = 0.0;
    ReplicaRouter zero_router(2, neutral);
    require(zero_router.place(prefill_job, states, 2U) == 0, "replica 0 gets one 500-token prefill");
    for (int i = 0; i < 30; ++i) {
        require(zero_router.place(decode_job, states, 1U) == 1, "replica 1 gets an active decoder");
        zero_router.first_token(1, decode_job, 0.0);
    }
    require(zero_router.place(short_req, states) == 1,
        "cohort_dilation = 0 fails to penalize 30 active decoders before estimates diverge");
}

void session_escape_when_full() {
    require(!ReplicaRouterOptions{}.session_escape_when_full, "session escape is opt-in");
    auto options = smart();
    options.session_escape_when_full = true;
    std::vector<ReplicaState> states{worker(1), worker(1)};

    // Full-prompt request escapes a full pinned holder to an idle peer and re-binds there.
    {
        ReplicaRouter router(2, options);
        auto req = job("hello full prompt", 64, "conv-full");
        req.full_prompt = true;
        require(router.place(req, states) == 0, "session starts on replica 0 (now full)");
        require(router.place(req, states) == 1 && router.last_reason() == RouteReason::load,
            "full-prompt request escapes full pinned holder to idle peer");
        require(router.session_replica("conv-full") == 1, "escaped session re-binds to the idle peer");
    }

    // State-only request (full_prompt = false) stays pinned even when holder is full and peer is idle.
    {
        ReplicaRouter router(2, options);
        auto req = job("delta", 64, "conv-state");
        require(!req.full_prompt, "default RouteRequest is state-only");
        require(router.place(req, states) == 0, "session starts on replica 0 (now full)");
        require(router.place(req, states) == kNoReplica && router.last_reason() == RouteReason::saturated,
            "state-only pinned request stays pinned even when holder is full and peer is idle");
        require(router.session_replica("conv-state") == 0, "state-only session remains bound to holder");
    }

    // Full-prompt request does NOT escape when the peer is busy (not idle).
    {
        ReplicaRouter router(2, options);
        std::vector<ReplicaState> busy_peer{worker(1), worker(2)};
        auto req = job("hello full prompt", 64, "conv-busy");
        req.full_prompt = true;
        auto filler = job("other", 64);
        require(router.place(req, busy_peer) == 0, "session starts on replica 0 (now full)");
        require(router.place(filler, busy_peer) == 1, "peer has an active request (no longer idle)");
        require(router.place(req, busy_peer) == kNoReplica && router.last_reason() == RouteReason::saturated,
            "session does not escape to a non-idle peer");
    }

    // route_request_from_http marks stateless generation routes full_prompt, and /v1/sessions/* state-only.
    RouteKeyStorage storage;
    const auto chat = route_request_from_http("/v1/chat/completions", "conv-1",
        R"({"model":"m","messages":[{"role":"user","content":"hi"}]})", storage);
    require(chat.full_prompt, "chat completions carries full prompt");
    const auto sess = route_request_from_http("/v1/sessions/conv-1/generate", "",
        R"({"prompt":"next turn"})", storage);
    require(!sess.full_prompt, "session generate route is state-only");
}

void prefix_table_associative_and_forget() {
    // 16 entries -> 4 sets x 4 ways (kPrefixWays == 4).
    constexpr std::size_t kEntries = 16;
    constexpr std::size_t kSets = kEntries / ReplicaRouter::kPrefixWays;
    ReplicaRouter router(2, kEntries, 64);

    // Find 5 distinct 1-block prompts that all map to the same set index (set 0).
    std::vector<std::string> colliding;
    for (std::size_t id = 0; colliding.size() < 5 && id < 10000; ++id) {
        const std::string p = conversation(5000 + id, 1);
        const std::uint64_t h = router.prefix_hash(p);
        require(h != 0, "full block produces a non-zero prefix hash");
        if (h % kSets == 0U) colliding.push_back(p);
    }
    require(colliding.size() == 5, "found five prompts colliding on the same set index");
    require(router.prefix_hash("short") == 0, "prompt shorter than one block has no prefix hash");

    // Insert 4 colliding prefixes into the same set, steering alternating replicas.
    for (std::size_t i = 0; i < 4; ++i) {
        const std::vector<ReplicaState> steer{replica(i % 2 ? 2 : 0), replica(i % 2 ? 0 : 2)};
        require(router.place(request(colliding[i]), steer) == i % 2, "colliding prefix placed on steered replica");
        router.finished(i % 2, request(colliding[i]));
    }
    // All 4 colliding prefixes stay resident (no direct-mapped thrashing) and keep sticky routing.
    for (std::size_t i = 0; i < 4; ++i) {
        require(router.matching_blocks(colliding[i], i % 2) == 1, "all 4 colliding prefixes stay resident in the set");
        const std::vector<ReplicaState> slight_bias{replica(i % 2 ? 0 : 1), replica(i % 2 ? 1 : 0)};
        require(router.place(request(colliding[i]), slight_bias) == i % 2 && router.last_reason() == RouteReason::prefix,
            "resident colliding prefix routes by prefix affinity");
        router.finished(i % 2, request(colliding[i]));
    }

    // Refresh colliding[0] so colliding[1] is now the least recently used entry in the full 4-way set.
    const std::vector<ReplicaState> idle{replica(0), replica(0)};
    require(router.place(request(colliding[0]), idle) == 0 && router.last_reason() == RouteReason::prefix,
        "touching colliding[0] refreshes its LRU recency");
    router.finished(0, request(colliding[0]));

    // Insert a 5th colliding prefix into the full set: LRU (colliding[1]) must be evicted, others stay.
    const std::vector<ReplicaState> steer0{replica(0), replica(2)};
    require(router.place(request(colliding[4]), steer0) == 0, "5th colliding prefix placed");
    router.finished(0, request(colliding[4]));
    require(router.matching_blocks(colliding[1], 1) == 0, "LRU prefix in full 4-way set is evicted");
    require(router.matching_blocks(colliding[0], 0) == 1, "recently touched prefix survives eviction");
    require(router.matching_blocks(colliding[2], 0) == 1, "newer prefix 2 survives eviction");
    require(router.matching_blocks(colliding[3], 1) == 1, "newer prefix 3 survives eviction");
    require(router.matching_blocks(colliding[4], 0) == 1, "newly inserted prefix 4 is resident");

    // forget_prefix(prefix_hash, replica) clears stale worker affinity so subsequent requests rebalance.
    const std::vector<ReplicaState> favor1{replica(1), replica(0)};
    require(router.place(request(colliding[0]), favor1) == 0 && router.last_reason() == RouteReason::prefix,
        "before forget_prefix, sticky affinity holds replica 0 despite 1-slot imbalance");
    router.finished(0, request(colliding[0]));

    // Record colliding[2] on replica 1 as well so we can verify forget_prefix clears only the target replica.
    const std::vector<ReplicaState> force1{replica(3), replica(0)};
    require(router.place(request(colliding[2]), force1) == 1, "colliding[2] also cached on replica 1");
    router.finished(1, request(colliding[2]));
    require(router.matching_blocks(colliding[2], 0) == 1 && router.matching_blocks(colliding[2], 1) == 1,
        "both replicas hold colliding[2]");
    router.forget_prefix(router.prefix_hash(colliding[2]), 0);
    require(router.matching_blocks(colliding[2], 0) == 0 && router.matching_blocks(colliding[2], 1) == 1,
        "forget_prefix(hash, replica) drops only the evicted replica");

    // Clear colliding[0] on replica 0 and confirm rebalancing to replica 1.
    router.forget_prefix(router.prefix_hash(colliding[0]), 0);
    require(router.matching_blocks(colliding[0], 0) == 0, "forget_prefix(hash, replica) clears affinity");
    require(router.place(request(colliding[0]), favor1) == 1 && router.last_reason() == RouteReason::load,
        "after forget_prefix, request rebalances by load to replica 1");
    router.finished(1, request(colliding[0]));

    // Out-of-range replica and zero hash are safely ignored.
    router.forget_prefix(std::uint64_t{0}, 0);
    router.forget_prefix(router.prefix_hash(colliding[3]), 99);
    require(router.matching_blocks(colliding[3], 1) == 1, "invalid forget_prefix calls do not disturb valid entries");

    // forget_prefix(prompt_bytes, replica) clears every block of a multi-block prompt.
    const std::string multi = conversation(6000, 4);
    require(router.place(request(multi), steer0) == 0, "multi-block prompt placed on replica 0");
    router.finished(0, request(multi));
    require(router.matching_blocks(multi, 0) == 4, "all 4 blocks recorded");
    router.forget_prefix(multi, 0);
    require(router.matching_blocks(multi, 0) == 0, "forget_prefix(prompt_bytes, replica) clears full chain");
    require(router.place(request(multi), favor1) == 1 && router.last_reason() == RouteReason::load,
        "multi-block prompt rebalances after forget_prefix");
    router.finished(1, request(multi));
}

void n_node_prefix_stickiness_and_heterogeneous_cluster() {
    // Prefix stickiness across a mask of 4 nodes: verify multi-holder bitmask tracking,
    // cheapest-holder selection among 3+ nodes, and targeted forget_prefix.
    ReplicaRouterOptions opts;
    opts.affinity_entries = 256;
    opts.block_bytes = 64;
    opts.work = WorkPolicy::priced;
    opts.slot_cap = true;
    opts.idle_peer_guard = true;
    ReplicaRouter router(4, opts);

    std::vector<ReplicaState> idle4(4, replica(0));
    const std::string shared = prompt('P', 6, 'a', 8);

    // Seed the same prefix on nodes 0, 2, and 3 by excluding the others during warmup.
    for (const std::size_t target : {std::size_t{0}, std::size_t{2}, std::size_t{3}}) {
        const std::uint64_t excl = 0b1111ULL & ~(1ULL << target);
        auto req = request(shared);
        req.prompt_tokens = 2048;
        req.estimated_tokens = 2100;
        const auto placed = router.place(req, idle4, excl);
        require(placed == target, "seeded prefix on expected node");
        router.first_token(placed, req);
        router.finished(placed, req, {true});
        require(router.matching_blocks(shared, target) == 8, "8 blocks recorded for node");
    }
    require(router.matching_blocks(shared, 1) == 0, "node 1 does not hold prefix");

    // Make nodes 0 and 2 busy while nodes 1 (cold) and 3 (warm) are idle:
    // router must stick to idle prefix holder node 3 (not cold node 1, not busy 0/2).
    std::vector<ReplicaState> mixed = idle4;
    mixed[0].capacity.slots_busy = 3;
    mixed[2].capacity.slots_busy = 2;
    const auto followup_prompt = prompt('P', 6, 'b', 8);
    auto followup = request(followup_prompt);
    followup.prompt_tokens = 2048;
    followup.estimated_tokens = 2100;
    const auto chosen = router.place(followup, mixed);
    require(chosen == 3 && router.last_reason() == RouteReason::prefix,
        "prefix mask across 3+ holders picks idle holder node 3");
    router.finished(chosen, followup);

    // Forgetting followup prefix on node 3 leaves holders 0 and 2 intact on the shared 6-block prefix;
    // with node 0 busy and node 2 idle, node 2 wins.
    router.forget_prefix(followup.prompt_bytes, 3);
    require(router.matching_blocks(followup.prompt_bytes, 3) == 0 &&
        router.matching_blocks(followup.prompt_bytes, 0) == 6 &&
        router.matching_blocks(followup.prompt_bytes, 2) == 6,
        "forget_prefix clears only target bit in 4-node mask");
    mixed[2].capacity.slots_busy = 0;
    const auto chosen2 = router.place(followup, mixed);
    require(chosen2 == 2 && router.last_reason() == RouteReason::prefix,
        "remaining holder node 2 in mask wins after node 3 evicted");
    router.finished(chosen2, followup);

    // Heterogeneous 3-node adaptive cluster with differing execution_identity and per-worker curves.
    ClusterPolicy policy;
    policy.execution_identity = "hetero-3node";
    policy.curve.local_ms = {10, 12, 14, 16};
    policy.curve.worker_local_ms = {
        {10, 12, 14, 16}, // 128G fast
        {10, 12, 14, 16}, // 128G fast
        {18, 22, 26, 30}, // 64G slower
    };
    policy.prefill_ms_per_ktok = 100;
    policy.long_prefill_tokens = 4096;
    policy.prefix_credit = 0.9;
    policy.min_gain = 0.03;

    ReplicaRouterOptions hopts = opts;
    hopts.allow_heterogeneous = true;
    hopts.cluster = policy;
    ReplicaRouter hrouter(3, hopts);

    std::vector<ReplicaState> hstates(3, replica(0));
    hstates[0].worker_instance_id = "halo-a";
    hstates[0].execution_identity = "hip-128g";
    hstates[1].worker_instance_id = "halo-b";
    hstates[1].execution_identity = "hip-128g";
    hstates[2].worker_instance_id = "node-c";
    hstates[2].execution_identity = "cuda-64g";
    hstates[2].capacity.slots_total = 2;

    auto req = request(shared);
    req.prompt_tokens = 256;
    req.estimated_tokens = 512;
    const auto a = hrouter.place(req, hstates);
    hrouter.first_token(a, req);
    const auto b = hrouter.place(req, hstates);
    hrouter.first_token(b, req);
    require((a == 0 && b == 1) || (a == 1 && b == 0),
        "heterogeneous 3-node cluster places first two requests on the two fast nodes");
    require(hrouter.cluster_counters().last.mode == ClusterExecutionMode::replicated_dp,
        "C=2 on 3 heterogeneous independent nodes enters replicated_dp");
    hrouter.finished(a, req, {true});
    hrouter.finished(b, req, {true});
}

void prefix_eviction_status_parsing_and_forget_all() {
    // 1. Backwards-compatible status without prefix_cache leaves epoch 0 and empty eviction lists.
    const auto legacy = replica_state_from_status(
        R"({"state":"ready","worker_instance_id":"w0","capacity":{"slots_total":4,"slots_busy":0,"queue_depth":0}})");
    require(legacy && legacy->healthy && legacy->prefix_eviction_epoch == 0U &&
            legacy->evicted_prefix_chains.empty() && legacy->evicted_prefix_prompts.empty() &&
            !legacy->prefix_full_invalidation, "legacy status without prefix_cache parses cleanly");

    // 2. Exact 64-bit chain hashes (> 2^53) and hex digests parse without double-precision truncation.
    const std::uint64_t hi_hash = 0xFEDCBA9876543211ULL;
    const std::uint64_t hex_hash = 0x0123456789ABCDEFULL;
    const std::string body =
        "{\"state\":\"ready\",\"worker_instance_id\":\"w0\","
        "\"capacity\":{\"slots_total\":4,\"slots_busy\":0,\"queue_depth\":0},"
        "\"prefix_cache\":{\"eviction_epoch\":7,"
        "\"evicted_chains\":[" + std::to_string(hi_hash) + ",0],"
        "\"evicted_digests\":[\"0x0123456789abcdef\",\"fedcba9876543211\",\"raw-prompt-key\"],"
        "\"full_invalidation\":false}}";
    const auto parsed = replica_state_from_status(body);
    require(parsed && parsed->healthy && parsed->prefix_eviction_epoch == 7U && !parsed->prefix_full_invalidation,
            "prefix_cache epoch and flags parsed");
    require(parsed->evicted_prefix_chains.size() == 3U &&
            parsed->evicted_prefix_chains[0] == hi_hash &&
            parsed->evicted_prefix_chains[1] == hex_hash &&
            parsed->evicted_prefix_chains[2] == hi_hash,
            "64-bit chain hashes and hex digests parsed bit-exact without double loss");
    require(parsed->evicted_prefix_prompts.size() == 1U &&
            parsed->evicted_prefix_prompts[0] == "raw-prompt-key",
            "non-hex digest preserved as prompt key");

    // 3. prefix_chain_hashes returns all full-block hashes; forget_all_prefixes clears prefixes
    //    on the target replica while keeping named sessions and EWMA estimates intact.
    ReplicaRouterOptions opts;
    opts.affinity_entries = 128;
    opts.block_bytes = 64;
    opts.work = WorkPolicy::priced;
    opts.estimator_warmup_samples = 0;
    ReplicaRouter router(3, opts);

    std::vector<ReplicaState> st(3, replica(0));
    const std::string pA = prompt('A', 4, 'x', 4);
    const std::string pB = prompt('B', 4, 'y', 4);
    const auto chainsA = router.prefix_chain_hashes(pA);
    require(chainsA.size() == 4U && chainsA.back() == router.prefix_hash(pA),
            "prefix_chain_hashes matches block depth and deepest prefix_hash");

    RouteRequest reqA = request(pA, "sess-0");
    reqA.prompt_tokens = 256;
    reqA.estimated_tokens = 320;
    require(router.place(reqA, st, 0b110ULL) == 0, "seed pA and sess-0 on worker 0");
    router.first_token(0, reqA, 50.0);
    router.finished(0, reqA, {true, 100.0, 11});
    const double ewma_before = router.ewma_ms_per_token(0);
    require(ewma_before > 0.0, "worker 0 EWMA populated");

    RouteRequest reqB = request(pB);
    require(router.place(reqB, st, 0b110ULL) == 0, "seed pB on worker 0");
    router.finished(0, reqB);
    require(router.matching_blocks(pA, 0) == 4 && router.matching_blocks(pB, 0) == 4, "both prompts tracked on worker 0");

    // Targeted forget via full chain hash list clears only pA.
    for (const std::uint64_t h : chainsA) router.forget_prefix(h, 0);
    require(router.matching_blocks(pA, 0) == 0 && router.matching_blocks(pB, 0) == 4,
            "targeted forget_prefix drops only pA");

    // forget_all_prefixes clears remaining pB on worker 0 without touching sess-0 or EWMA.
    router.forget_all_prefixes(0);
    require(router.matching_blocks(pB, 0) == 0, "forget_all_prefixes drops remaining prefix chains on worker 0");
    require(router.session_replica("sess-0") == 0, "forget_all_prefixes preserves named session binding");
    require(router.ewma_ms_per_token(0) == ewma_before, "forget_all_prefixes preserves decode EWMA");
}

} // namespace

int main() {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    try {
        least_load();
        probe_snapshot();
        work_aware_placement();
        test_pair_capacity();
        session_stickiness();
        session_table();
        chain_survives_overwritten_blocks();
        prefix_affinity();
        unhealthy_and_excluded();
        status_and_request_parsing();
        multimodal_route_key();
        kv_reservation();
        dual_phase_ledger();
        burst_alternates();
        idle_peer_guard();
        slot_cap();
        kv_bucket_tie();
        speed_asymmetry();
        estimator_recovery();
        neutral_cohort_term();
        control_requests();
        admission_queue();
        queue_bounds_overtaking();
        queue_turn_order();
        queue_exception_safety();
        published_capacity();
        option_validation();
        cohort_dilation_steers_from_heavy_decode();
        session_escape_when_full();
        prefix_table_associative_and_forget();
        n_node_prefix_stickiness_and_heterogeneous_cluster();
        prefix_eviction_status_parsing_and_forget_all();
    } catch (const std::exception& e) {
        std::cerr << "replica_router_tests: " << e.what() << "\n";
        return 1;
    }
    std::cout << "replica_router_tests: ok\n";
    return 0;
}
