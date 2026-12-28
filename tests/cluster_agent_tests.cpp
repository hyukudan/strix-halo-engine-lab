#include "strix/deploy/cluster_agent.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define EXPECT(expr) expect((expr), #expr, __LINE__)

strix::deploy::RandomBytesFn fixed_rng(std::uint8_t seed) {
    return [state = seed](std::uint8_t* out, std::size_t len) mutable {
        for (std::size_t i = 0; i < len; ++i) {
            state = static_cast<std::uint8_t>(state * 37u + 17u + i);
            out[i] = state;
        }
        return true;
    };
}

strix::deploy::RandomBytesFn failing_rng() {
    return [](std::uint8_t* /*out*/, std::size_t /*len*/) {
        return false;
    };
}

strix::deploy::NodeCompatibility make_compat(
    const std::string& model_sha =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") {
    strix::deploy::NodeCompatibility c;
    c.build_version = "0.9.0-test";
    c.execution_identity = "exec-id-abc123";
    c.model_id = "qwen3.8-flash";
    c.model_sha256["model.strix"] = model_sha;
    c.model_sha256["tokenizer.json"] =
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    return c;
}

void test_crypto_and_rng_fail_closed() {
    // Standard FIPS 180-4 SHA-256 test vectors.
    EXPECT(strix::deploy::sha256_hex("") ==
           "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT(strix::deploy::sha256_hex("abc") ==
           "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // OS CSPRNG smoke check.
    std::array<std::uint8_t, 32> buf{};
    EXPECT(strix::deploy::os_random_bytes(buf.data(), buf.size()));
    bool any_nonzero = false;
    for (const auto b : buf) {
        if (b != 0) any_nonzero = true;
    }
    EXPECT(any_nonzero);

    // Fail closed on RNG failure: never emit "0000-0000".
    EXPECT(!strix::deploy::generate_join_code_raw(failing_rng()).has_value());

    EXPECT(strix::deploy::constant_time_equal("7KQ4-M2XD", "7KQ4-M2XD"));
    EXPECT(!strix::deploy::constant_time_equal("7KQ4-M2XD", "7KQ4-M2XE"));
    EXPECT(!strix::deploy::constant_time_equal("7KQ4-M2XD", "7KQ4-M2X"));
    EXPECT(!strix::deploy::constant_time_equal("", "a"));

    const auto code = strix::deploy::generate_join_code_raw(fixed_rng(42));
    EXPECT(code.has_value());
    EXPECT(code->size() == 9u);
    EXPECT((*code)[4] == '-');
    for (std::size_t i = 0; i < code->size(); ++i) {
        if (i == 4) continue;
        const char ch = (*code)[i];
        EXPECT(ch != 'I' && ch != 'L' && ch != 'O' && ch != 'U');
    }

    // Crockford tolerant normalization: lowercase, I/L -> 1, O -> 0, optional hyphen.
    const auto norm = strix::deploy::normalize_join_code("ilo0 2345");
    EXPECT(norm.has_value());
    EXPECT(*norm == "1100-2345");
    EXPECT(!strix::deploy::normalize_join_code("1234-567U").has_value());
    EXPECT(!strix::deploy::normalize_join_code("1234").has_value());

    const auto parsed = strix::deploy::parse_join_target("7kq4-m2xd@192.168.1.20:8090");
    EXPECT(parsed.has_value());
    EXPECT(parsed->code == "7KQ4-M2XD");
    EXPECT(parsed->address == "192.168.1.20:8090");

    const auto parsed_no_addr = strix::deploy::parse_join_target("7KQ4-M2XD");
    EXPECT(parsed_no_addr.has_value());
    EXPECT(parsed_no_addr->code == "7KQ4-M2XD");
    EXPECT(parsed_no_addr->address.empty());

    EXPECT(!strix::deploy::parse_join_target("7KQ4-M2XD@").has_value());

    // ClusterAgent::init fails closed when RNG fails (role stays none).
    const strix::deploy::NodeIdentity leader_id{"leader-a", strix::deploy::sha256_hex("leader-key")};
    strix::deploy::ClusterAgent agent(leader_id, make_compat());
    const auto bad_init = agent.init(1'700'000'000ULL, 600, 5, failing_rng());
    EXPECT(!bad_init.ok);
    EXPECT(bad_init.error_code == "rng_failure");
    EXPECT(bad_init.join_code.empty());
    EXPECT(agent.role() == strix::deploy::NodeRole::none);
}

void test_join_code_monotonic_ttl_lockout_and_single_use() {
    using clock = std::chrono::steady_clock;
    strix::deploy::JoinCodeGate gate;
    const std::uint64_t t_wall = 1'700'000'000ULL;
    const auto t0 = clock::time_point{std::chrono::seconds(1000)};

    // Issue fails closed on RNG error without arming gate.
    EXPECT(!gate.issue(t_wall, 60, 3, failing_rng(), t0).has_value());
    EXPECT(!gate.active(t0));

    const auto code = gate.issue(t_wall, /*ttl_s=*/60, /*max_attempts=*/3, fixed_rng(7), t0);
    EXPECT(code.has_value());
    EXPECT(gate.active(t0));
    EXPECT(gate.active(t0 + std::chrono::seconds(60)));
    EXPECT(!gate.active(t0 + std::chrono::seconds(61)));

    // Monotonic TTL expiration (independent of wall clock).
    EXPECT(gate.verify(*code, t0 + std::chrono::seconds(61)) ==
           strix::deploy::JoinCodeStatus::expired);

    // Peek does not consume; consume marks used and rejects replay.
    EXPECT(gate.validate_peek(*code, t0 + std::chrono::seconds(10)) ==
           strix::deploy::JoinCodeStatus::valid);
    EXPECT(!gate.consumed());
    gate.consume();
    EXPECT(gate.consumed());
    EXPECT(!gate.active(t0 + std::chrono::seconds(10)));
    EXPECT(gate.verify(*code, t0 + std::chrono::seconds(10)) ==
           strix::deploy::JoinCodeStatus::already_consumed);

    // Max-attempts lockout: even the correct code fails once locked out.
    const auto code2 = gate.issue(t_wall, /*ttl_s=*/60, /*max_attempts=*/3, fixed_rng(19), t0);
    EXPECT(code2.has_value());
    std::string wrong = *code2;
    wrong[8] = (wrong[8] == '0') ? '1' : '0';
    EXPECT(gate.verify(wrong, t0 + std::chrono::seconds(1)) ==
           strix::deploy::JoinCodeStatus::mismatch);
    EXPECT(gate.attempts_remaining() == 2u);
    EXPECT(gate.verify("bad", t0 + std::chrono::seconds(2)) ==
           strix::deploy::JoinCodeStatus::invalid_format);
    EXPECT(gate.attempts_remaining() == 1u);
    EXPECT(gate.verify(wrong, t0 + std::chrono::seconds(3)) ==
           strix::deploy::JoinCodeStatus::locked_out);
    EXPECT(gate.locked_out());
    EXPECT(gate.attempts_remaining() == 0u);
    EXPECT(gate.verify(*code2, t0 + std::chrono::seconds(4)) ==
           strix::deploy::JoinCodeStatus::locked_out);
}

void test_pinned_key_trust_refusal_and_mdns_cap() {
    const std::string fp_a = strix::deploy::sha256_hex("node-a-pubkey");
    const std::string fp_b = strix::deploy::sha256_hex("node-b-pubkey");
    const std::string fp_evil = strix::deploy::sha256_hex("evil-pubkey");

    strix::deploy::PeerAllowlist allow;

    // Invalid fingerprint hex from mDNS must be rejected.
    EXPECT(!allow.record_discovered("bad-fp", "192.168.1.9:8080", "not-a-sha256", 99));
    EXPECT(!allow.find("bad-fp").has_value());

    // mDNS discovers only — never grants trust.
    EXPECT(allow.record_discovered("node-a", "192.168.1.10:8080", fp_a, 100));
    EXPECT(allow.verify_pinned("node-a", fp_a) == strix::deploy::TrustStatus::discovery_only);
    EXPECT(allow.authenticate("node-a", fp_a, "tok") == strix::deploy::TrustStatus::discovery_only);
    EXPECT(allow.verify_pinned("unknown-node", fp_a) == strix::deploy::TrustStatus::untrusted_peer);

    // Attempting to pin with DiscoverySource::mdns must refuse trust.
    EXPECT(allow.pin_peer({"node-b", fp_b}, "192.168.1.11:8080",
                          strix::deploy::DiscoverySource::mdns, "tok-b", 101) ==
           strix::deploy::TrustStatus::discovery_only);
    EXPECT(allow.verify_pinned("node-b", fp_b) == strix::deploy::TrustStatus::discovery_only);

    // Explicit pin succeeds and authenticates with matching token only.
    EXPECT(allow.pin_peer({"node-a", fp_a}, "192.168.1.10:8080",
                          strix::deploy::DiscoverySource::join_exchange, "secret-token-a", 102) ==
           strix::deploy::TrustStatus::trusted);
    EXPECT(allow.verify_pinned("node-a", fp_a) == strix::deploy::TrustStatus::trusted);
    EXPECT(allow.verify_pinned("node-a", fp_evil) == strix::deploy::TrustStatus::fingerprint_mismatch);
    EXPECT(allow.authenticate("node-a", fp_a, "wrong-token") == strix::deploy::TrustStatus::unauthorized);
    EXPECT(allow.authenticate("node-a", fp_a, "secret-token-a") == strix::deploy::TrustStatus::trusted);

    // Duplicate join_exchange must NOT silently overwrite existing pinned peer token.
    EXPECT(allow.pin_peer({"node-a", fp_a}, "192.168.1.10:8080",
                          strix::deploy::DiscoverySource::join_exchange, "replacement-token", 103) ==
           strix::deploy::TrustStatus::duplicate_peer);
    EXPECT(allow.authenticate("node-a", fp_a, "secret-token-a") == strix::deploy::TrustStatus::trusted);

    // Re-pinning with a different fingerprint must fail instead of silently replacing.
    EXPECT(allow.pin_peer({"node-a", fp_evil}, "192.168.1.10:8080",
                          strix::deploy::DiscoverySource::manual_pin, "new-tok", 104) ==
           strix::deploy::TrustStatus::fingerprint_mismatch);

    // mDNS cannot overwrite or downgrade an already-pinned peer.
    EXPECT(!allow.record_discovered("node-a", "10.0.0.99:8080", fp_evil, 105));
    EXPECT(allow.verify_pinned("node-a", fp_a) == strix::deploy::TrustStatus::trusted);

    // Cache cap: filling past kMaxDiscoveredPeers evicts oldest untrusted, keeps pinned node-a.
    for (std::size_t i = 0; i < strix::deploy::PeerAllowlist::kMaxDiscoveredPeers + 20; ++i) {
        const std::string id = "mdns-" + std::to_string(i);
        const std::string fp = strix::deploy::sha256_hex(id);
        EXPECT(allow.record_discovered(id, "192.168.2.1:8080", fp, 200 + i));
    }
    EXPECT(allow.verify_pinned("node-a", fp_a) == strix::deploy::TrustStatus::trusted);
    std::size_t untrusted = 0;
    for (const auto& p : allow.peers()) {
        if (!p.trusted) ++untrusted;
    }
    EXPECT(untrusted == strix::deploy::PeerAllowlist::kMaxDiscoveredPeers);
}

void test_transport_ordering_nan_rejection_and_slow_tcp_warning() {
    using strix::deploy::LinkCandidate;
    using strix::deploy::LinkTransport;

    // 1. Measured RDMA beats measured USB4 beats measured TCP.
    {
        std::vector<LinkCandidate> links = {
            {LinkTransport::tcp, "192.168.1.20:8080", 1.2, 120.0, 1, true, true},
            {LinkTransport::usb4, "169.254.1.2:8080", 3.1, 40.0, 2, true, true},
            {LinkTransport::rdma, "10.10.0.2:8080", 11.5, 8.0, 1, true, true},
        };
        const auto topo = strix::deploy::select_cluster_topology(links);
        EXPECT(topo.ok);
        EXPECT(topo.selected_transport == LinkTransport::rdma);
        EXPECT(!topo.slow_link_warning);
        EXPECT(topo.warnings.empty());
        EXPECT(topo.to_json().find("\"slow_link\":false") != std::string::npos);
    }

    // 2. Non-finite (NaN/inf) and negative rates/RTTs are rejected cleanly before sorting.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<LinkCandidate> links = {
            {LinkTransport::rdma, "10.10.0.1:8080", nan, 5.0, 1, true, true},
            {LinkTransport::rdma, "10.10.0.2:8080", inf, 5.0, 1, true, true},
            {LinkTransport::rdma, "10.10.0.3:8080", -1.0, 5.0, 1, true, true},
            {LinkTransport::rdma, "10.10.0.4:8080", 10.0, nan, 1, true, true},
            {LinkTransport::usb4, "169.254.1.2:8080", 3.2, 35.0, 2, true, true},
        };
        const auto topo = strix::deploy::select_cluster_topology(links);
        EXPECT(topo.ok);
        EXPECT(topo.selected_transport == LinkTransport::usb4);
        EXPECT(!topo.warnings.empty());
    }

    // 3. Measured USB4 beats unmeasured RDMA.
    {
        std::vector<LinkCandidate> links = {
            {LinkTransport::rdma, "10.10.0.2:8080", 0.0, 0.0, 1, false, true},
            {LinkTransport::usb4, "169.254.1.2:8080", 3.2, 35.0, 2, true, true},
        };
        const auto topo = strix::deploy::select_cluster_topology(links);
        EXPECT(topo.ok);
        EXPECT(topo.selected_transport == LinkTransport::usb4);
        EXPECT(!topo.slow_link_warning);
    }

    // 4. TCP fallback MUST set slow_link_warning and emit explicit "slow link" notice.
    {
        std::vector<LinkCandidate> links = {
            {LinkTransport::tcp, "192.168.1.20:8080", 0.9, 250.0, 1, true, true},
        };
        const auto topo = strix::deploy::select_cluster_topology(links, "replica", /*allow_tcp_fallback=*/true);
        EXPECT(topo.ok);
        EXPECT(topo.selected_transport == LinkTransport::tcp);
        EXPECT(topo.slow_link_warning);
        bool saw_slow_link = false;
        for (const auto& w : topo.warnings) {
            if (w.find("slow link") != std::string::npos) saw_slow_link = true;
        }
        EXPECT(saw_slow_link);
        const std::string json = topo.to_json();
        EXPECT(json.find("\"slow_link\":true") != std::string::npos);
        EXPECT(json.find("slow link") != std::string::npos);
    }

    // 5. With allow_tcp_fallback = false, TCP-only is refused with slow_link_warning.
    {
        std::vector<LinkCandidate> links = {
            {LinkTransport::tcp, "192.168.1.20:8080", 0.9, 250.0, 1, true, true},
        };
        const auto topo = strix::deploy::select_cluster_topology(links, "split", /*allow_tcp_fallback=*/false);
        EXPECT(!topo.ok);
        EXPECT(topo.slow_link_warning);
    }
}

void test_compatibility_gate_hash_mismatch() {
    const auto local = make_compat();
    auto matching = make_compat();
    EXPECT(strix::deploy::check_compatibility(local, matching).ok);

    matching.model_sha256["model.strix"] =
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    EXPECT(strix::deploy::check_compatibility(local, matching).ok);

    auto bad = make_compat("cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc");
    bad.build_version = "0.8.9-old";
    bad.execution_identity = "exec-id-different";
    bad.model_sha256["extra.bin"] =
        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
    const auto res = strix::deploy::check_compatibility(local, bad);
    EXPECT(!res.ok);
    EXPECT(res.reasons.size() == 4u);
}

void test_authenticated_replica_lifecycle_ownership_and_self_leave() {
    using clock = std::chrono::steady_clock;
    const auto compat = make_compat();
    const strix::deploy::NodeIdentity leader_id{"leader-a", strix::deploy::sha256_hex("leader-key")};
    const strix::deploy::NodeIdentity peer_b{"worker-b", strix::deploy::sha256_hex("worker-b-key")};
    const strix::deploy::NodeIdentity peer_c{"worker-c", strix::deploy::sha256_hex("worker-c-key")};

    strix::deploy::ClusterAgent agent(leader_id, compat);
    const std::uint64_t t0 = 1'700'000'100ULL;
    const auto mono0 = clock::time_point{std::chrono::seconds(5000)};

    // init
    const auto init_res = agent.init(t0, 600, 5, fixed_rng(11), mono0);
    EXPECT(init_res.ok);
    EXPECT(!init_res.join_code.empty());
    EXPECT(agent.role() == strix::deploy::NodeRole::leader);

    // mDNS peer observed before join must NOT be able to call add_replica.
    EXPECT(agent.observe_mdns_peer(peer_b.node_id, "192.168.1.20:8080", peer_b.fingerprint, t0 + 1));
    const strix::deploy::AuthContext mdns_auth{peer_b.node_id, peer_b.fingerprint, "forged"};
    strix::deploy::AddReplicaRequest add_req;
    add_req.worker_instance_id = "inst-worker-b-1";
    add_req.endpoint = "http://192.168.1.20:8080";
    add_req.compatibility = compat;
    add_req.start_healthy = false;  // exercise joining -> healthy transition
    add_req.links = {{strix::deploy::LinkTransport::usb4, "169.254.1.2:8080", 3.1, 42.0, 2, true, true}};

    const auto unauth_add = agent.add_replica(mdns_auth, add_req, t0 + 2);
    EXPECT(!unauth_add.ok);
    EXPECT(unauth_add.error_code == "discovery_only");

    // Failed join (self node_id collision) must NOT consume join code.
    strix::deploy::JoinRequest self_join;
    self_join.join_code = init_res.join_code;
    self_join.peer = leader_id;
    self_join.peer_endpoint = "http://127.0.0.1:8080";
    self_join.compatibility = compat;
    self_join.links = add_req.links;
    EXPECT(agent.join(self_join, t0 + 3, fixed_rng(20), mono0 + std::chrono::seconds(3)).error_code ==
           "invalid_peer");

    // Failed join (compat mismatch) must NOT consume join code.
    strix::deploy::JoinRequest bad_compat_join = self_join;
    bad_compat_join.peer = peer_b;
    bad_compat_join.peer_endpoint = "http://192.168.1.20:8080";
    bad_compat_join.compatibility =
        make_compat("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee");
    EXPECT(agent.join(bad_compat_join, t0 + 4, fixed_rng(21), mono0 + std::chrono::seconds(4)).error_code ==
           "compat_mismatch");

    // Failed join (RNG failure) must NOT consume join code.
    strix::deploy::JoinRequest good_join = bad_compat_join;
    good_join.compatibility = compat;
    EXPECT(agent.join(good_join, t0 + 4, failing_rng(), mono0 + std::chrono::seconds(4)).error_code ==
           "rng_failure");

    // Join with the STILL-UNCONSUMED code now succeeds!
    const auto join_res = agent.join(good_join, t0 + 5, fixed_rng(99), mono0 + std::chrono::seconds(5));
    EXPECT(join_res.ok);
    EXPECT(!join_res.issued_auth_token.empty());

    // Replay of consumed code is rejected.
    EXPECT(agent.join(good_join, t0 + 6, fixed_rng(100), mono0 + std::chrono::seconds(6)).error_code ==
           "already_consumed");

    // Pin worker-c manually to test ownership enforcement.
    EXPECT(agent.pin_peer_manual(peer_c, "http://192.168.1.22:8080", "tok-worker-c", t0 + 6) ==
           strix::deploy::TrustStatus::trusted);

    // Pin leader's own admin token so leader-authorized calls authenticate too.
    EXPECT(agent.pin_peer_manual(leader_id, "http://127.0.0.1:8090", "tok-leader", t0 + 6) ==
           strix::deploy::TrustStatus::trusted);

    // status JSON must never leak plaintext join_code or bearer token.
    const auto status_json = agent.status(mono0 + std::chrono::seconds(6)).to_json();
    EXPECT(status_json.find("\"schema\":\"strix-cluster-v1\"") != std::string::npos);
    EXPECT(status_json.find(init_res.join_code) == std::string::npos);
    EXPECT(status_json.find(join_res.issued_auth_token) == std::string::npos);
    EXPECT(status_json.find("tok-worker-c") == std::string::npos);

    const strix::deploy::AuthContext auth_b{
        peer_b.node_id, peer_b.fingerprint, join_res.issued_auth_token};
    const strix::deploy::AuthContext auth_c{
        peer_c.node_id, peer_c.fingerprint, "tok-worker-c"};
    const strix::deploy::AuthContext auth_leader{
        leader_id.node_id, leader_id.fingerprint, "tok-leader"};
    const strix::deploy::AuthContext bad_token_auth{
        peer_b.node_id, peer_b.fingerprint, "wrong-bearer-token"};

    EXPECT(agent.add_replica(bad_token_auth, add_req, t0 + 7).error_code == "unauthorized");

    // Hash mismatch replica rejected even when authenticated.
    auto bad_add = add_req;
    bad_add.worker_instance_id = "inst-bad";
    bad_add.endpoint = "http://192.168.1.21:8080";
    bad_add.compatibility = make_compat("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
    EXPECT(agent.add_replica(auth_b, bad_add, t0 + 8).error_code == "compat_mismatch");

    // Valid add_replica -> joining -> mark_replica_healthy -> healthy.
    const auto add_res = agent.add_replica(auth_b, add_req, t0 + 10);
    EXPECT(add_res.ok);
    EXPECT(agent.replicas().size() == 1u);
    EXPECT(agent.replicas()[0].state == strix::deploy::ReplicaLifecycle::joining);

    // Non-owner worker-c cannot mark healthy, drain, or remove worker-b's replica.
    EXPECT(agent.mark_replica_healthy(auth_c, add_req.worker_instance_id, t0 + 11).error_code ==
           "forbidden");
    EXPECT(agent.drain_replica(auth_c, add_req.worker_instance_id, t0 + 11).error_code ==
           "forbidden");
    EXPECT(agent.remove_replica(auth_c, add_req.worker_instance_id, true, t0 + 11).error_code ==
           "forbidden");

    // Owner worker-b marks replica healthy.
    EXPECT(agent.mark_replica_healthy(auth_b, add_req.worker_instance_id, t0 + 12).ok);
    EXPECT(agent.replicas()[0].state == strix::deploy::ReplicaLifecycle::healthy);

    // Duplicate rejected.
    EXPECT(agent.add_replica(auth_b, add_req, t0 + 13).error_code == "duplicate_replica");

    // Removing a healthy replica without draining first is refused.
    EXPECT(agent.remove_replica(auth_b, add_req.worker_instance_id, false, t0 + 14).error_code ==
           "not_draining");

    // Drain with in-flight > 0 refuses remove until in_flight == 0 (or force=true).
    EXPECT(agent.set_replica_in_flight(add_req.worker_instance_id, 2));
    const auto drain_res = agent.drain_replica(auth_b, add_req.worker_instance_id, t0 + 15);
    EXPECT(drain_res.ok);
    EXPECT(agent.replicas()[0].state == strix::deploy::ReplicaLifecycle::draining);
    EXPECT(agent.remove_replica(auth_b, add_req.worker_instance_id, false, t0 + 16).error_code ==
           "in_flight_requests");

    EXPECT(agent.set_replica_in_flight(add_req.worker_instance_id, 0));
    const auto remove_res = agent.remove_replica(auth_leader, add_req.worker_instance_id, false, t0 + 17);
    EXPECT(remove_res.ok);
    EXPECT(agent.replicas().empty());

    // Self-leave clears allowlist, revokes all tokens, resets role to none.
    EXPECT(agent.leave("", t0 + 18).ok);
    EXPECT(agent.role() == strix::deploy::NodeRole::none);
    EXPECT(agent.replicas().empty());
    EXPECT(agent.add_replica(auth_b, add_req, t0 + 19).error_code == "invalid_state");
    EXPECT(agent.drain_replica(auth_b, add_req.worker_instance_id, t0 + 19).error_code == "invalid_state");
    EXPECT(agent.remove_replica(auth_b, add_req.worker_instance_id, true, t0 + 19).error_code == "invalid_state");

    // Re-init after self-leave: previously revoked peer token is still gone.
    const auto reinit = agent.init(t0 + 20, 600, 5, fixed_rng(33), mono0 + std::chrono::seconds(20));
    EXPECT(reinit.ok);
    EXPECT(agent.add_replica(auth_b, add_req, t0 + 21).error_code == "untrusted_peer");
}

} // namespace

int main() {
    test_crypto_and_rng_fail_closed();
    test_join_code_monotonic_ttl_lockout_and_single_use();
    test_pinned_key_trust_refusal_and_mdns_cap();
    test_transport_ordering_nan_rejection_and_slow_tcp_warning();
    test_compatibility_gate_hash_mismatch();
    test_authenticated_replica_lifecycle_ownership_and_self_leave();

    if (g_failures == 0) {
        std::cout << "cluster_agent_tests: ALL PASSED\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "cluster_agent_tests: " << g_failures << " FAILURE(S)\n";
    return EXIT_FAILURE;
}
