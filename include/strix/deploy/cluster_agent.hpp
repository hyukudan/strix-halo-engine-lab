#pragma once

// Cluster Node Agent, Measured-Link Topology Generator, and Authenticated Replica Join/Drain Protocol.
// Dependency-light C++20 module (standard library + OS CSPRNG only; no TLS/HTTP server embedded).
// Implements items #13, #14, and #15 of the distribution & cluster UX roadmap:
//   - Short-lived one-time Crockford Base32 join codes (XXXX-XXXX) with monotonic TTL, lockout,
//     constant-time compare, fail-closed OS CSPRNG, and consume-on-commit.
//   - Explicit node identity pinning (mDNS discovers only; never grants trust; capped cache).
//   - NOTE: Transport layer (TLS/mTLS or signed request envelope) MUST verify proof-of-possession
//     of the pinned peer key. Bearer tokens alone authenticate the session issued by join().
//   - Measured-link topology selection (rdma > usb4 > tcp with explicit "slow link" warning).
//   - Pre-load compatibility gate (build_version, execution_identity, model SHA-256 hashes).
//   - Thread-safe state machine & JSON contract for init, join, status, leave, add_replica,
//     mark_replica_healthy, drain_replica, remove_replica.

#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::deploy {

inline constexpr std::string_view kClusterSchemaV1 = "strix-cluster-v1";
inline constexpr std::string_view kTopologySchemaV1 = "strix-cluster-topology-v1";

// ---------------------------------------------------------------------------
// Cryptographic & encoding helpers
// ---------------------------------------------------------------------------

// Constant-time equality comparison for secrets, join codes, tokens, and digests.
[[nodiscard]] bool constant_time_equal(std::string_view a, std::string_view b) noexcept;

// Lowercase 64-hex-digit SHA-256 digest of `data`.
[[nodiscard]] std::string sha256_hex(std::string_view data);

// Validate and normalize a 64-hex-digit SHA-256 string to lowercase.
// Returns std::nullopt if length != 64 or any character is not a hex digit.
[[nodiscard]] std::optional<std::string> normalize_sha256_hex(std::string_view hex);

// OS CSPRNG byte generator (BCryptGenRandom on Windows; getrandom / /dev/urandom on POSIX).
// Returns false on failure (callers MUST fail closed).
using RandomBytesFn = std::function<bool(std::uint8_t* out, std::size_t len)>;
[[nodiscard]] bool os_random_bytes(std::uint8_t* out, std::size_t len) noexcept;

// Crockford Base32 join code generator (format: XXXX-XXXX, 40 bits of entropy).
// Excludes ambiguous I, L, O, U when encoding; normalizes I/L -> 1 and O -> 0 when decoding.
// Returns std::nullopt if the RNG fails (never returns a predictable/zero code).
[[nodiscard]] std::optional<std::string> generate_join_code_raw(const RandomBytesFn& rng = {});
[[nodiscard]] std::optional<std::string> normalize_join_code(std::string_view code);

struct ParsedJoinTarget {
    std::string code;     // Normalized "XXXX-XXXX"
    std::string address;  // Optional host or host:port after '@', empty if omitted
};
// Parses "7KQ4-M2XD" or "7KQ4-M2XD@192.168.1.20" or "7KQ4-M2XD@192.168.1.20:8090".
[[nodiscard]] std::optional<ParsedJoinTarget> parse_join_target(std::string_view input);

// ---------------------------------------------------------------------------
// Join code lifecycle (monotonic TTL, max-attempts lockout, consume-on-commit)
// ---------------------------------------------------------------------------

enum class JoinCodeStatus {
    valid,
    invalid_format,
    mismatch,
    expired,
    locked_out,
    already_consumed,
    no_active_code,
};
[[nodiscard]] std::string_view join_code_status_name(JoinCodeStatus status) noexcept;

class JoinCodeGate {
public:
    static constexpr std::uint64_t kDefaultTtlSeconds = 600;
    static constexpr std::uint32_t kDefaultMaxAttempts = 5;

    // Generates and arms a new one-time code, replacing any previous code.
    // Returns std::nullopt if the RNG fails (gate is NOT armed).
    // Uses steady_clock for TTL expiry so wall-clock rollback cannot revive an expired code.
    std::optional<std::string> issue(
        std::uint64_t now_unix_s,
        std::uint64_t ttl_s = kDefaultTtlSeconds,
        std::uint32_t max_attempts = kDefaultMaxAttempts,
        const RandomBytesFn& rng = {},
        std::chrono::steady_clock::time_point now_steady = std::chrono::steady_clock::now());

    // Checks a candidate code WITHOUT consuming it on success (so downstream checks can run first).
    // Failed format/mismatch increments failure count and locks out at max_attempts.
    [[nodiscard]] JoinCodeStatus validate_peek(
        std::string_view candidate,
        std::chrono::steady_clock::time_point now_steady = std::chrono::steady_clock::now());

    // Marks the currently armed valid code as consumed. Call only after join succeeds.
    void consume() noexcept;

    // Convenience: validate_peek() + consume() on JoinCodeStatus::valid.
    [[nodiscard]] JoinCodeStatus verify(
        std::string_view candidate,
        std::chrono::steady_clock::time_point now_steady = std::chrono::steady_clock::now());

    void revoke() noexcept;

    [[nodiscard]] bool active(
        std::chrono::steady_clock::time_point now_steady = std::chrono::steady_clock::now()) const noexcept;
    [[nodiscard]] bool consumed() const noexcept { return consumed_; }
    [[nodiscard]] bool locked_out() const noexcept { return locked_out_; }
    [[nodiscard]] std::uint64_t expires_at_unix_s() const noexcept { return expires_at_unix_s_; }
    [[nodiscard]] std::uint32_t failed_attempts() const noexcept { return failed_attempts_; }
    [[nodiscard]] std::uint32_t max_attempts() const noexcept { return max_attempts_; }
    [[nodiscard]] std::uint32_t attempts_remaining() const noexcept;

private:
    bool armed_ = false;
    bool consumed_ = false;
    bool locked_out_ = false;
    std::string code_hash_;  // SHA-256 of normalized "XXXX-XXXX"
    std::uint64_t expires_at_unix_s_ = 0;  // Informational display only (never used for expiry!)
    std::chrono::steady_clock::time_point expires_at_steady_{};
    std::uint32_t failed_attempts_ = 0;
    std::uint32_t max_attempts_ = kDefaultMaxAttempts;
};

// ---------------------------------------------------------------------------
// Node identity pinning (mDNS discovers only; never grants trust)
// ---------------------------------------------------------------------------

enum class DiscoverySource {
    mdns,            // Untrusted discovery hint only
    manual_pin,      // Operator explicitly pinned fingerprint
    join_exchange,   // Authenticated one-time join code exchange
};
[[nodiscard]] std::string_view discovery_source_name(DiscoverySource source) noexcept;

struct NodeIdentity {
    std::string node_id;
    std::string fingerprint;  // Normalized 64-hex SHA-256 of node key material
};

struct PeerRecord {
    std::string node_id;
    std::string fingerprint;
    std::string endpoint;
    DiscoverySource source = DiscoverySource::mdns;
    bool trusted = false;
    std::string auth_token_hash;  // SHA-256 of session bearer token (empty if untrusted)
    std::uint64_t updated_at_unix_s = 0;
};

enum class TrustStatus {
    trusted,
    untrusted_peer,
    discovery_only,
    fingerprint_mismatch,
    duplicate_peer,
    unauthorized,
    forbidden,
};
[[nodiscard]] std::string_view trust_status_name(TrustStatus status) noexcept;

class PeerAllowlist {
public:
    static constexpr std::size_t kMaxDiscoveredPeers = 256;

    // Records an mDNS-discovered peer. NEVER marks it trusted, NEVER overwrites a pinned peer,
    // validates SHA-256 fingerprint hex format, and evicts oldest untrusted entry when capped.
    bool record_discovered(std::string_view node_id,
                           std::string_view endpoint,
                           std::string_view fingerprint,
                           std::uint64_t now_unix_s);

    // Explicitly pins a peer identity after join-code exchange or operator confirmation.
    // Refuses to silently overwrite an existing pinned peer's fingerprint or join-exchange token.
    [[nodiscard]] TrustStatus pin_peer(const NodeIdentity& identity,
                                       std::string_view endpoint,
                                       DiscoverySource source,
                                       std::string_view auth_token_plain,
                                       std::uint64_t now_unix_s);

    // Verifies that `node_id` is pinned (not merely mDNS-discovered) and matches `fingerprint`.
    [[nodiscard]] TrustStatus verify_pinned(std::string_view node_id,
                                            std::string_view fingerprint) const noexcept;

    // Verifies pinned identity AND constant-time bearer token for router control operations.
    [[nodiscard]] TrustStatus authenticate(std::string_view node_id,
                                           std::string_view fingerprint,
                                           std::string_view bearer_token) const noexcept;

    bool revoke(std::string_view node_id);
    void clear() noexcept;
    [[nodiscard]] std::optional<PeerRecord> find(std::string_view node_id) const;
    [[nodiscard]] std::vector<PeerRecord> peers() const;

private:
    std::map<std::string, PeerRecord> peers_;
};

// ---------------------------------------------------------------------------
// Measured-link topology generator (rdma > usb4 > tcp + slow-link warning)
// ---------------------------------------------------------------------------

enum class LinkTransport {
    unknown,
    tcp,
    usb4,
    rdma,
};
[[nodiscard]] std::string_view link_transport_name(LinkTransport t) noexcept;
[[nodiscard]] LinkTransport parse_link_transport(std::string_view s) noexcept;

struct LinkCandidate {
    LinkTransport transport = LinkTransport::unknown;
    std::string peer_endpoint;
    double measured_gbps = 0.0;
    double rtt_us = 0.0;
    std::uint32_t streams = 1;
    bool measured = false;
    bool rx_errors_ok = true;
};

struct TopologyDecision {
    bool ok = false;
    std::string mode = "replica";  // "replica" | "split"
    LinkTransport selected_transport = LinkTransport::unknown;
    std::string peer_endpoint;
    double measured_gbps = 0.0;
    double rtt_us = 0.0;
    std::uint32_t streams = 0;
    bool measured = false;
    bool slow_link_warning = false;
    std::string reason;
    std::vector<std::string> warnings;

    [[nodiscard]] std::string to_json() const;  // strix-cluster-topology-v1
};

// Ranks link candidates strictly as: measured > unmeasured, then rdma > usb4 > tcp,
// then rx_errors_ok, then higher measured_gbps, then lower rtt_us, then streams.
// Rejects/skips candidates with non-finite (NaN/inf) or negative rates or RTTs.
// If TCP is chosen, ALWAYS sets slow_link_warning = true and emits an explicit "slow link" warning.
// If `allow_tcp_fallback` is false and only TCP is available, returns ok = false with refusal reason.
[[nodiscard]] TopologyDecision select_cluster_topology(
    const std::vector<LinkCandidate>& candidates,
    std::string_view mode = "replica",
    bool allow_tcp_fallback = true);

// ---------------------------------------------------------------------------
// Pre-load compatibility gate
// ---------------------------------------------------------------------------

struct NodeCompatibility {
    std::string build_version;
    std::string execution_identity;
    std::string model_id;
    std::map<std::string, std::string> model_sha256;  // relative asset name -> 64-hex SHA-256
};

struct CompatibilityResult {
    bool ok = false;
    std::vector<std::string> reasons;  // All detected mismatches
};

[[nodiscard]] CompatibilityResult check_compatibility(const NodeCompatibility& local,
                                                      const NodeCompatibility& peer);

// ---------------------------------------------------------------------------
// Cluster Node Agent state machine & authenticated replica lifecycle
// ---------------------------------------------------------------------------

enum class NodeRole {
    none,
    leader,
    member,
};
[[nodiscard]] std::string_view node_role_name(NodeRole role) noexcept;

enum class ReplicaLifecycle {
    joining,
    healthy,
    draining,
    removed,
};
[[nodiscard]] std::string_view replica_lifecycle_name(ReplicaLifecycle state) noexcept;

struct ManagedReplica {
    std::string worker_instance_id;
    std::string endpoint;
    std::string node_id;
    ReplicaLifecycle state = ReplicaLifecycle::joining;
    std::uint64_t in_flight = 0;
    TopologyDecision topology;
    std::uint64_t updated_at_unix_s = 0;
};

struct AuthContext {
    std::string caller_node_id;
    std::string caller_fingerprint;
    std::string bearer_token;
};

struct JoinRequest {
    std::string join_code;
    NodeIdentity peer;
    std::string peer_endpoint;
    NodeCompatibility compatibility;
    std::vector<LinkCandidate> links;
    bool allow_tcp_fallback = true;
};

struct AddReplicaRequest {
    std::string worker_instance_id;
    std::string endpoint;
    NodeCompatibility compatibility;
    std::vector<LinkCandidate> links;
    bool start_healthy = true;
    bool allow_tcp_fallback = true;
};

struct AgentResult {
    bool ok = false;
    std::string op;
    std::string error_code = "ok";
    std::string message;
    std::string join_code;           // Populated only by init()
    std::string issued_auth_token;   // Populated only by successful join()
    std::vector<std::string> warnings;
    std::string payload_json;        // Optional op-specific JSON object

    [[nodiscard]] std::string to_json() const;  // strix-cluster-v1
};

class ClusterAgent {
public:
    ClusterAgent(NodeIdentity local_identity, NodeCompatibility local_compat);

    // Initialize this node as a cluster leader and issue a one-time join code.
    // Fails closed with error_code="rng_failure" if CSPRNG fails (stays NodeRole::none).
    AgentResult init(
        std::uint64_t now_unix_s,
        std::uint64_t join_ttl_s = JoinCodeGate::kDefaultTtlSeconds,
        std::uint32_t max_attempts = JoinCodeGate::kDefaultMaxAttempts,
        const RandomBytesFn& rng = {},
        std::chrono::steady_clock::time_point now_steady = std::chrono::steady_clock::now());

    // Admit a joining peer node (atomic under internal mutex):
    //   1. Checks role == leader.
    //   2. Peeks join code (monotonic TTL, lockout, constant-time compare).
    //   3. Rejects self node_id and already-pinned node_id (never silently overwrites tokens).
    //   4. Checks pre-load compatibility and measured-link topology.
    //   5. Generates CSPRNG bearer token (fail closed) and pins peer identity.
    //   6. Consumes join code ONLY after all checks and pinning succeed.
    AgentResult join(
        const JoinRequest& req,
        std::uint64_t now_unix_s,
        const RandomBytesFn& rng = {},
        std::chrono::steady_clock::time_point now_steady = std::chrono::steady_clock::now());

    // Read-only cluster status JSON snapshot (never exposes the plaintext join code or bearer tokens).
    [[nodiscard]] AgentResult status(
        std::chrono::steady_clock::time_point now_steady = std::chrono::steady_clock::now()) const;

    // Leave the cluster (self: revokes ALL peers/tokens, clears replicas, resets role to none)
    // or remove a specified peer node.
    AgentResult leave(std::string_view target_node_id, std::uint64_t now_unix_s);

    // Authenticated router replica control operations (item #15).
    // All require role == leader and authenticated caller.
    // mark_replica_healthy, drain_replica, and remove_replica also enforce replica ownership
    // (only the owning `replica.node_id` or the authenticated leader `local_identity_.node_id`).
    AgentResult add_replica(const AuthContext& auth,
                            const AddReplicaRequest& req,
                            std::uint64_t now_unix_s);
    AgentResult mark_replica_healthy(const AuthContext& auth,
                                     std::string_view worker_or_endpoint,
                                     std::uint64_t now_unix_s);
    AgentResult drain_replica(const AuthContext& auth,
                              std::string_view worker_or_endpoint,
                              std::uint64_t now_unix_s);
    AgentResult remove_replica(const AuthContext& auth,
                               std::string_view worker_or_endpoint,
                               bool force,
                               std::uint64_t now_unix_s);

    // Updates the router-observed in-flight request count for safe drain-before-remove checks.
    bool set_replica_in_flight(std::string_view worker_or_endpoint, std::uint64_t in_flight);

    // Record an mDNS discovery hint (untrusted; cannot authenticate or join without join code / pin).
    bool observe_mdns_peer(std::string_view node_id,
                           std::string_view endpoint,
                           std::string_view fingerprint,
                           std::uint64_t now_unix_s);

    // Explicitly pre-pin a peer (e.g. out-of-band operator trust) with a caller-provided bearer token.
    TrustStatus pin_peer_manual(const NodeIdentity& identity,
                                std::string_view endpoint,
                                std::string_view bearer_token,
                                std::uint64_t now_unix_s);

    [[nodiscard]] NodeRole role() const noexcept;
    [[nodiscard]] const NodeIdentity& identity() const noexcept { return local_identity_; }
    [[nodiscard]] const NodeCompatibility& compatibility() const noexcept { return local_compat_; }
    [[nodiscard]] std::vector<ManagedReplica> replicas() const;

private:
    std::optional<std::size_t> find_replica_index_locked(std::string_view worker_or_endpoint) const;
    TrustStatus verify_control_auth_locked(const AuthContext& auth) const;
    bool caller_owns_replica_locked(const AuthContext& auth, const ManagedReplica& rep) const noexcept;

    mutable std::mutex mutex_;
    NodeIdentity local_identity_;
    NodeCompatibility local_compat_;
    NodeRole role_ = NodeRole::none;
    JoinCodeGate join_gate_;
    PeerAllowlist allowlist_;
    std::vector<ManagedReplica> replicas_;
};

} // namespace strix::deploy
