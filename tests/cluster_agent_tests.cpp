#include "strix/deploy/cluster_agent.hpp"

#include <cstdlib>
#include <iostream>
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

void test_crypto_and_join_code_format() {
    // Standard FIPS 180-4 SHA-256 test vectors.
    EXPECT(strix::deploy::sha256_hex("") ==
           "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT(strix::deploy::sha256_hex("abc") ==
           "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    EXPECT(strix::deploy::constant_time_equal("7KQ4-M2XD", "7KQ4-M2XD"));
    EXPECT(!strix::deploy::constant_time_equal("7KQ4-M2XD", "7KQ4-M2XE"));
    EXPECT(!strix::deploy::constant_time_equal("7KQ4-M2XD", "7KQ4-M2X"));
    EXPECT(!strix::deploy::constant_time_equal("", "a"));

    const std::string code = strix::deploy::generate_join_code_raw(fixed_rng(42));
    EXPECT(code.size() == 9u);
    EXPECT(code[4] == '-');
    for (std::size_t i = 0; i < code.size(); ++i) {
        if (i == 4) continue;
        const char ch = code[i];
        EXPECT(ch != 'I' && ch != 'L' && ch != 'O' && ch != 'U');
    }

    // Crockford tolerant normalization: lowercase, I/L -> 1, O -> 0, optional hyphen.
    const auto norm = strix::deploy::normalize_join_code("ilo0 2345");
    EXPECT(norm.has_value());
    EXPECT(*norm == "1100-2345");
    EXPECT(!strix::deploy::normalize_join_code("1234-567U").has_value());  // U is invalid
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
}

void test_join_code_ttl_lockout_and_single_use() {
    strix::deploy::JoinCodeGate gate;
    const std::uint64_t t0 = 1'700'000'000ULL;
    const std::string code = gate.issue(t0, /*ttl_s=*/60, /*max_attempts=*/3, fixed_rng(7));
    EXPECT(gate.active(t0));
    EXPECT(gate.active(t0 + 60));
    EXPECT(!gate.active(t0 + 61));

    // TTL expiration.
    EXPECT(gate.verify(code, t0 + 61) == strix::deploy::JoinCodeStatus::expired);

    // Valid consumption and replay rejection.
    EXPECT(gate.verify(code, t0 + 10) == strix::deploy::JoinCodeStatus::valid);
    EXPECT(gate.consumed());
    EXPECT(!gate.active(t0 + 10));
    EXPECT(gate.verify(code, t0 + 10) == strix::deploy::JoinCodeStatus::already_consumed);

    // Max-attempts lockout: even the correct code fails once locked out.
    const std::string code2 = gate.issue(t0, /*ttl_s=*/60, /*max_attempts=*/3, fixed_rng(19));
    std::string wrong = code2;
    wrong[8] = (wrong[8] == '0') ? '1' : '0';
    EXPECT(gate.verify(wrong, t0 + 1) == strix::deploy::JoinCodeStatus::mismatch);
    EXPECT(gate.attempts_remaining() == 2u);
    EXPECT(gate.verify("bad", t0 + 2) == strix::deploy::JoinCodeStatus::invalid_format);
    EXPECT(gate.attempts_remaining() == 1u);
    EXPECT(gate.verify(wrong, t0 + 3) == strix::deploy::JoinCodeStatus::locked_out);
    EXPECT(gate.locked_out());
    EXPECT(gate.attempts_remaining() == 0u);
    EXPECT(gate.verify(code2, t0 + 4) == strix::deploy::JoinCodeStatus::locked_out);
}

void test_pinned_key_trust_refusal() {
    const std::string fp_a = strix::deploy::sha256_hex("node-a-pubkey");
    const std::string fp_b = strix::deploy::sha256_hex("node-b-pubkey");
    const std::string fp_evil = strix::deploy::sha256_hex("evil-pubkey");

    strix::deploy::PeerAllowlist allow;

    // mDNS discovers only — never grants trust.
    allow.record_discovered("node-a", "192.168.1.10:8080", fp_a, 100);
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

    // Re-pinning with a different fingerprint must fail instead of silently replacing.
    EXPECT(allow.pin_peer({"node-a", fp_evil}, "192.168.1.10:8080",
                          strix::deploy::DiscoverySource::manual_pin, "new-tok", 103) ==
           strix::deploy::TrustStatus::fingerprint_mismatch);
    // mDNS cannot overwrite or downgrade an already-pinned peer.
    allow.record_discovered("node-a", "10.0.0.99:8080", fp_evil, 104);
    EXPECT(allow.verify_pinned("node-a", fp_a) == strix::deploy::TrustStatus::trusted);
}

void test_transport_ordering_and_slow_tcp_warning() {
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

    // 2. Measured USB4 beats unmeasured RDMA.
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

    // 3. TCP fallback MUST set slow_link_warning and emit explicit "slow link" notice.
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

    // 4. With allow_tcp_fallback = false, TCP-only is refused with slow_link_warning.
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

    // Uppercase hex normalizes cleanly and still passes.
    matching.model_sha256["model.strix"] =
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    EXPECT(strix::deploy::check_compatibility(local, matching).ok);

    // Mismatched hash, build_version, execution_identity, and extra asset all reported.
    auto bad = make_compat("cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc");
    bad.build_version = "0.8.9-old";
    bad.execution_identity = "exec-id-different";
    bad.model_sha256["extra.bin"] =
        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
    const auto res = strix::deploy::check_compatibility(local, bad);
    EXPECT(!res.ok);
    EXPECT(res.reasons.size() == 4u);
}

void test_authenticated_replica_lifecycle() {
    const auto compat = make_compat();
    const strix::deploy::NodeIdentity leader_id{"leader-a", strix::deploy::sha256_hex("leader-key")};
    const strix::deploy::NodeIdentity peer_id{"worker-b", strix::deploy::sha256_hex("worker-b-key")};

    strix::deploy::ClusterAgent agent(leader_id, compat);
    const std::uint64_t t0 = 1'700'000'100ULL;

    // init
    const auto init_res = agent.init(t0, 600, 5, fixed_rng(11));
    EXPECT(init_res.ok);
    EXPECT(!init_res.join_code.empty());
    EXPECT(agent.role() == strix::deploy::NodeRole::leader);

    // mDNS peer observed before join must NOT be able to call add_replica.
    agent.observe_mdns_peer(peer_id.node_id, "192.168.1.20:8080", peer_id.fingerprint, t0 + 1);
    const strix::deploy::AuthContext mdns_auth{peer_id.node_id, peer_id.fingerprint, "forged"};
    strix::deploy::AddReplicaRequest add_req;
    add_req.worker_instance_id = "inst-worker-b-1";
    add_req.endpoint = "http://192.168.1.20:8080";
    add_req.compatibility = compat;
    add_req.links = {{strix::deploy::LinkTransport::usb4, "169.254.1.2:8080", 3.1, 42.0, 2, true, true}};

    const auto unauth_add = agent.add_replica(mdns_auth, add_req, t0 + 2);
    EXPECT(!unauth_add.ok);
    EXPECT(unauth_add.error_code == "discovery_only");

    // join with valid code, matching compat, and measured USB4 link.
    strix::deploy::JoinRequest join_req;
    join_req.join_code = init_res.join_code;
    join_req.peer = peer_id;
    join_req.peer_endpoint = "http://192.168.1.20:8080";
    join_req.compatibility = compat;
    join_req.links = add_req.links;

    const auto join_res = agent.join(join_req, t0 + 5, fixed_rng(99));
    EXPECT(join_res.ok);
    EXPECT(!join_res.issued_auth_token.empty());

    // status JSON must never leak plaintext join_code or bearer token.
    const auto status_json = agent.status(t0 + 6).to_json();
    EXPECT(status_json.find("\"schema\":\"strix-cluster-v1\"") != std::string::npos);
    EXPECT(status_json.find(init_res.join_code) == std::string::npos);
    EXPECT(status_json.find(join_res.issued_auth_token) == std::string::npos);

    const strix::deploy::AuthContext valid_auth{
        peer_id.node_id, peer_id.fingerprint, join_res.issued_auth_token};
    const strix::deploy::AuthContext bad_token_auth{
        peer_id.node_id, peer_id.fingerprint, "wrong-bearer-token"};

    // Wrong bearer token rejected.
    EXPECT(agent.add_replica(bad_token_auth, add_req, t0 + 7).error_code == "unauthorized");

    // Hash mismatch replica rejected even when authenticated.
    auto bad_add = add_req;
    bad_add.worker_instance_id = "inst-bad";
    bad_add.endpoint = "http://192.168.1.21:8080";
    bad_add.compatibility = make_compat("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
    EXPECT(agent.add_replica(valid_auth, bad_add, t0 + 8).error_code == "compat_mismatch");

    // Valid add_replica -> healthy.
    const auto add_res = agent.add_replica(valid_auth, add_req, t0 + 10);
    EXPECT(add_res.ok);
    EXPECT(agent.replicas().size() == 1u);
    EXPECT(agent.replicas()[0].state == strix::deploy::ReplicaLifecycle::healthy);

    // Duplicate rejected.
    EXPECT(agent.add_replica(valid_auth, add_req, t0 + 11).error_code == "duplicate_replica");

    // Removing a healthy replica without draining first is refused.
    EXPECT(agent.remove_replica(valid_auth, add_req.worker_instance_id, false, t0 + 12).error_code ==
           "not_draining");

    // Drain -> Remove succeeds.
    const auto drain_res = agent.drain_replica(valid_auth, add_req.worker_instance_id, t0 + 13);
    EXPECT(drain_res.ok);
    EXPECT(agent.replicas()[0].state == strix::deploy::ReplicaLifecycle::draining);

    const auto remove_res = agent.remove_replica(valid_auth, add_req.worker_instance_id, false, t0 + 14);
    EXPECT(remove_res.ok);
    EXPECT(agent.replicas().empty());

    // Leave revokes peer credentials; subsequent control call fails.
    EXPECT(agent.leave(peer_id.node_id, t0 + 15).ok);
    EXPECT(agent.add_replica(valid_auth, add_req, t0 + 16).error_code == "untrusted_peer");
}

} // namespace

int main() {
    test_crypto_and_join_code_format();
    test_join_code_ttl_lockout_and_single_use();
    test_pinned_key_trust_refusal();
    test_transport_ordering_and_slow_tcp_warning();
    test_compatibility_gate_hash_mismatch();
    test_authenticated_replica_lifecycle();

    if (g_failures == 0) {
        std::cout << "cluster_agent_tests: ALL PASSED\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "cluster_agent_tests: " << g_failures << " FAILURE(S)\n";
    return EXIT_FAILURE;
}
