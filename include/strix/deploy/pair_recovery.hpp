#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace strix::deploy {

enum class PairState {
    healthy,
    peer_lost,
    returning_503,
    reconnecting,
    verifying_identity,
    local_fallback,
    failed
};

[[nodiscard]] std::string_view pair_state_name(PairState state) noexcept;

enum class PairActionKind {
    none,
    serve_sharded,
    serve_local_only,
    return_503,
    attempt_reconnect,
    verify_identity,
    escalate_failed
};

struct PairIdentity {
    std::string execution_identity;
    std::string model_id;
    std::string peer_instance_id;
    std::uint32_t world_size = 2;
    std::uint32_t peer_rank = 1;
};

struct PairRecoveryConfig {
    // Audit policy: continue locally ONLY if the model fits on one node; otherwise return 503
    // and reconnect. Never switch models silently.
    bool fits_locally = false;
    std::uint32_t initial_backoff_ms = 250;
    std::uint32_t max_backoff_ms = 30000;
    double backoff_multiplier = 2.0;
    std::uint32_t max_retries = 8;
    std::string expected_execution_identity;
    std::string expected_model_id;
    std::string local_instance_id;
    std::uint32_t expected_world_size = 2;
    std::uint32_t local_rank = 0;
    std::optional<std::uint32_t> expected_peer_rank = std::nullopt;
    std::uint32_t reconnect_timeout_ms = 10000;
    std::uint32_t verify_timeout_ms = 10000;
};

struct PairEvent {
    enum class Kind {
        peer_lost,
        tick,
        reconnect_transport_up,
        reconnect_transport_failed,
        identity_received,
        manual_reset
    };

    Kind kind = Kind::tick;
    std::uint64_t now_ms = 0;
    std::optional<PairIdentity> identity = std::nullopt;
    std::string reason;
};

struct PairTransition {
    PairState from = PairState::healthy;
    PairState to = PairState::healthy;
    PairActionKind action = PairActionKind::none;
    std::uint32_t http_status = 200;
    std::uint32_t attempt = 0;
    std::uint64_t next_retry_at_ms = 0;
    std::uint32_t backoff_ms = 0;
    std::string reason;
};

class PairRecoveryStateMachine {
public:
    explicit PairRecoveryStateMachine(PairRecoveryConfig config);

    [[nodiscard]] PairState state() const noexcept { return state_; }
    [[nodiscard]] std::uint32_t retry_count() const noexcept { return retry_count_; }
    [[nodiscard]] std::uint64_t next_retry_at_ms() const noexcept { return next_retry_at_ms_; }
    [[nodiscard]] std::uint32_t current_backoff_ms() const noexcept { return current_backoff_ms_; }
    [[nodiscard]] const PairRecoveryConfig& config() const noexcept { return config_; }

    [[nodiscard]] bool can_serve_requests() const noexcept {
        return state_ == PairState::healthy || state_ == PairState::local_fallback ||
               (config_.fits_locally && serving_locally_);
    }

    [[nodiscard]] bool should_return_503() const noexcept {
        return !can_serve_requests();
    }

    [[nodiscard]] PairTransition on_event(const PairEvent& event);
    [[nodiscard]] std::uint32_t compute_backoff_ms(std::uint32_t attempt) const noexcept;

    // Returns empty string if peer identity matches the admitted configuration; otherwise explains mismatch.
    [[nodiscard]] static std::string verify_identity(const PairRecoveryConfig& config,
                                                     const PairIdentity& peer);

private:
    PairRecoveryConfig config_;
    PairState state_ = PairState::healthy;
    std::uint32_t retry_count_ = 0;
    std::uint64_t next_retry_at_ms_ = 0;
    std::uint64_t phase_deadline_ms_ = 0;
    std::uint32_t current_backoff_ms_ = 0;
    bool serving_locally_ = false;
};

} // namespace strix::deploy
