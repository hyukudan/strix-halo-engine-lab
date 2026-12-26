#include "strix/deploy/pair_recovery.hpp"

#include <algorithm>
#include <cmath>

namespace strix::deploy {

std::string_view pair_state_name(PairState state) noexcept {
    switch (state) {
    case PairState::healthy: return "Healthy";
    case PairState::peer_lost: return "PeerLost";
    case PairState::returning_503: return "Returning503";
    case PairState::reconnecting: return "Reconnecting";
    case PairState::verifying_identity: return "VerifyingIdentity";
    case PairState::local_fallback: return "LocalFallback";
    case PairState::failed: return "Failed";
    }
    return "Unknown";
}

PairRecoveryStateMachine::PairRecoveryStateMachine(PairRecoveryConfig config)
    : config_(std::move(config)) {
    if (config_.max_backoff_ms < config_.initial_backoff_ms) {
        config_.max_backoff_ms = config_.initial_backoff_ms;
    }
    if (!(config_.backoff_multiplier >= 1.0)) {
        config_.backoff_multiplier = 2.0;
    }
}

std::uint32_t PairRecoveryStateMachine::compute_backoff_ms(std::uint32_t attempt) const noexcept {
    if (config_.initial_backoff_ms == 0) return 0;
    double value = static_cast<double>(config_.initial_backoff_ms);
    for (std::uint32_t i = 0; i < attempt; ++i) {
        value *= config_.backoff_multiplier;
        if (value >= static_cast<double>(config_.max_backoff_ms)) {
            return config_.max_backoff_ms;
        }
    }
    return static_cast<std::uint32_t>(
        std::min(value, static_cast<double>(config_.max_backoff_ms)));
}

std::string PairRecoveryStateMachine::verify_identity(const PairRecoveryConfig& config,
                                                      const PairIdentity& peer) {
    if (config.expected_model_id.empty()) {
        return "configuration missing expected_model_id";
    }
    if (config.expected_execution_identity.empty()) {
        return "configuration missing expected_execution_identity";
    }
    if (peer.peer_instance_id.empty()) {
        return "peer reported empty worker_instance_id";
    }
    if (!config.local_instance_id.empty() && peer.peer_instance_id == config.local_instance_id) {
        return "peer reported duplicate local worker_instance_id";
    }
    if (peer.model_id.empty()) {
        return "peer reported empty model_id";
    }
    if (peer.model_id != config.expected_model_id) {
        return "peer model mismatch (expected '" + config.expected_model_id + "', got '" +
               peer.model_id + "'); refusing silent model switch";
    }
    if (peer.execution_identity.empty()) {
        return "peer reported empty execution_identity";
    }
    if (peer.execution_identity != config.expected_execution_identity) {
        return "peer execution_identity mismatch (expected '" + config.expected_execution_identity +
               "', got '" + peer.execution_identity + "')";
    }
    if (config.expected_world_size == 0) {
        return "configuration has invalid expected_world_size (0)";
    }
    if (peer.world_size != config.expected_world_size) {
        return "peer world_size mismatch (expected " + std::to_string(config.expected_world_size) +
               ", got " + std::to_string(peer.world_size) + ")";
    }
    if (peer.peer_rank >= config.expected_world_size) {
        return "peer rank out of range (rank " + std::to_string(peer.peer_rank) +
               " >= world_size " + std::to_string(config.expected_world_size) + ")";
    }
    if (peer.peer_rank == config.local_rank) {
        return "peer reported duplicate local rank (" + std::to_string(peer.peer_rank) + ")";
    }
    if (config.expected_peer_rank.has_value() && peer.peer_rank != *config.expected_peer_rank) {
        return "peer rank mismatch (expected " + std::to_string(*config.expected_peer_rank) +
               ", got " + std::to_string(peer.peer_rank) + ")";
    }
    return {};
}

PairTransition PairRecoveryStateMachine::on_event(const PairEvent& event) {
    PairTransition tr;
    tr.from = state_;
    tr.to = state_;
    tr.attempt = retry_count_;
    tr.next_retry_at_ms = next_retry_at_ms_;
    tr.backoff_ms = current_backoff_ms_;

    const auto local_or_retry = [&](const std::string& reason, bool force_abort) -> PairTransition {
        if (config_.fits_locally) {
            state_ = PairState::local_fallback;
            serving_locally_ = true;
            current_backoff_ms_ = 0;
            next_retry_at_ms_ = 0;
            phase_deadline_ms_ = 0;
            tr.to = state_;
            tr.action = PairActionKind::serve_local_only;
            tr.http_status = 200;
            tr.backoff_ms = 0;
            tr.next_retry_at_ms = 0;
            tr.reason = reason;
            return tr;
        }
        if (force_abort || retry_count_ >= config_.max_retries) {
            state_ = PairState::failed;
            serving_locally_ = false;
            phase_deadline_ms_ = 0;
            tr.to = state_;
            tr.action = PairActionKind::escalate_failed;
            tr.http_status = 503;
            tr.reason = reason;
            return tr;
        }
        current_backoff_ms_ = compute_backoff_ms(retry_count_);
        next_retry_at_ms_ = event.now_ms + current_backoff_ms_;
        phase_deadline_ms_ = 0;
        state_ = PairState::returning_503;
        tr.to = state_;
        tr.action = PairActionKind::return_503;
        tr.http_status = 503;
        tr.backoff_ms = current_backoff_ms_;
        tr.next_retry_at_ms = next_retry_at_ms_;
        tr.reason = reason;
        return tr;
    };

    const std::uint32_t active_http = can_serve_requests() ? 200U : 503U;

    if (event.kind == PairEvent::Kind::manual_reset) {
        retry_count_ = 0;
        current_backoff_ms_ = 0;
        if (state_ == PairState::local_fallback) {
            // Never skip straight to Healthy with an unverified peer; reconnect & verify while serving locally.
            serving_locally_ = true;
            state_ = PairState::reconnecting;
            next_retry_at_ms_ = 0;
            phase_deadline_ms_ = event.now_ms + config_.reconnect_timeout_ms;
            tr.to = state_;
            tr.action = PairActionKind::attempt_reconnect;
            tr.http_status = 200;
            tr.attempt = 0;
            tr.next_retry_at_ms = 0;
            tr.backoff_ms = 0;
            tr.reason = event.reason.empty()
                            ? "manual reset from LocalFallback; reconnecting while continuing locally"
                            : event.reason;
            return tr;
        }
        if (state_ == PairState::healthy) {
            serving_locally_ = false;
            next_retry_at_ms_ = 0;
            phase_deadline_ms_ = 0;
            tr.to = PairState::healthy;
            tr.action = PairActionKind::serve_sharded;
            tr.http_status = 200;
            tr.attempt = 0;
            tr.next_retry_at_ms = 0;
            tr.backoff_ms = 0;
            tr.reason = event.reason.empty() ? "manual reset; already Healthy" : event.reason;
            return tr;
        }
        if (config_.fits_locally) {
            state_ = PairState::local_fallback;
            serving_locally_ = true;
            next_retry_at_ms_ = 0;
            phase_deadline_ms_ = 0;
            tr.to = state_;
            tr.action = PairActionKind::serve_local_only;
            tr.http_status = 200;
            tr.attempt = 0;
            tr.next_retry_at_ms = 0;
            tr.backoff_ms = 0;
            tr.reason = event.reason.empty()
                            ? "manual reset; continuing locally until peer is verified"
                            : event.reason;
            return tr;
        }
        state_ = PairState::returning_503;
        serving_locally_ = false;
        next_retry_at_ms_ = event.now_ms;
        phase_deadline_ms_ = 0;
        tr.to = state_;
        tr.action = PairActionKind::return_503;
        tr.http_status = 503;
        tr.attempt = 0;
        tr.next_retry_at_ms = next_retry_at_ms_;
        tr.backoff_ms = 0;
        tr.reason = event.reason.empty() ? "manual reset; ready to reconnect" : event.reason;
        return tr;
    }

    switch (state_) {
    case PairState::healthy:
        if (event.kind == PairEvent::Kind::peer_lost) {
            retry_count_ = 0;
            if (config_.fits_locally) {
                state_ = PairState::local_fallback;
                serving_locally_ = true;
                current_backoff_ms_ = 0;
                next_retry_at_ms_ = 0;
                phase_deadline_ms_ = 0;
                tr.to = state_;
                tr.action = PairActionKind::serve_local_only;
                tr.http_status = 200;
                tr.backoff_ms = 0;
                tr.next_retry_at_ms = 0;
                tr.reason = event.reason.empty()
                                ? "peer lost; model fits locally, continuing on single node"
                                : event.reason;
            } else {
                state_ = PairState::returning_503;
                serving_locally_ = false;
                current_backoff_ms_ = compute_backoff_ms(0);
                next_retry_at_ms_ = event.now_ms + current_backoff_ms_;
                phase_deadline_ms_ = 0;
                tr.to = state_;
                tr.action = PairActionKind::return_503;
                tr.http_status = 503;
                tr.backoff_ms = current_backoff_ms_;
                tr.next_retry_at_ms = next_retry_at_ms_;
                tr.reason = event.reason.empty()
                                ? "peer lost; model does not fit locally, returning 503 and scheduling reconnect"
                                : event.reason;
            }
            return tr;
        }
        tr.action = PairActionKind::serve_sharded;
        tr.http_status = 200;
        return tr;

    case PairState::peer_lost:
        if (config_.fits_locally) {
            state_ = PairState::local_fallback;
            serving_locally_ = true;
            phase_deadline_ms_ = 0;
            tr.to = state_;
            tr.action = PairActionKind::serve_local_only;
            tr.http_status = 200;
            tr.reason = "model fits locally; continuing on single node";
        } else {
            state_ = PairState::returning_503;
            serving_locally_ = false;
            current_backoff_ms_ = compute_backoff_ms(0);
            next_retry_at_ms_ = event.now_ms + current_backoff_ms_;
            phase_deadline_ms_ = 0;
            tr.to = state_;
            tr.action = PairActionKind::return_503;
            tr.http_status = 503;
            tr.backoff_ms = current_backoff_ms_;
            tr.next_retry_at_ms = next_retry_at_ms_;
            tr.reason = "model does not fit locally; returning 503 and scheduling reconnect";
        }
        return tr;

    case PairState::local_fallback:
        if (event.kind == PairEvent::Kind::reconnect_transport_up) {
            serving_locally_ = true;
            state_ = PairState::verifying_identity;
            phase_deadline_ms_ = event.now_ms + config_.verify_timeout_ms;
            tr.to = state_;
            tr.action = PairActionKind::verify_identity;
            tr.http_status = 200;
            tr.reason = "peer returned during local fallback; verifying identity while serving locally";
            return tr;
        }
        tr.action = PairActionKind::serve_local_only;
        tr.http_status = 200;
        return tr;

    case PairState::returning_503:
        if (event.kind == PairEvent::Kind::tick && event.now_ms >= next_retry_at_ms_) {
            if (retry_count_ >= config_.max_retries) {
                state_ = PairState::failed;
                phase_deadline_ms_ = 0;
                tr.to = state_;
                tr.action = PairActionKind::escalate_failed;
                tr.http_status = 503;
                tr.reason = "max reconnect retries exhausted (" + std::to_string(config_.max_retries) + ")";
                return tr;
            }
            ++retry_count_;
            state_ = PairState::reconnecting;
            phase_deadline_ms_ = event.now_ms + config_.reconnect_timeout_ms;
            tr.to = state_;
            tr.action = PairActionKind::attempt_reconnect;
            tr.http_status = 503;
            tr.attempt = retry_count_;
            tr.reason = "starting reconnect attempt " + std::to_string(retry_count_);
            return tr;
        }
        tr.action = PairActionKind::return_503;
        tr.http_status = 503;
        return tr;

    case PairState::reconnecting:
        if (event.kind == PairEvent::Kind::reconnect_transport_up) {
            state_ = PairState::verifying_identity;
            phase_deadline_ms_ = event.now_ms + config_.verify_timeout_ms;
            tr.to = state_;
            tr.action = PairActionKind::verify_identity;
            tr.http_status = active_http;
            tr.reason = config_.fits_locally && serving_locally_
                            ? "transport connected; verifying peer identity while serving locally"
                            : "transport connected; verifying peer identity";
            return tr;
        }
        if (event.kind == PairEvent::Kind::reconnect_transport_failed ||
            event.kind == PairEvent::Kind::peer_lost) {
            const std::string msg = event.reason.empty()
                                        ? "reconnect attempt failed; backing off"
                                        : event.reason;
            return local_or_retry(msg, false);
        }
        if (event.kind == PairEvent::Kind::tick && config_.reconnect_timeout_ms > 0 &&
            event.now_ms >= phase_deadline_ms_) {
            const std::string msg = event.reason.empty()
                                        ? "reconnect attempt timed out"
                                        : event.reason;
            return local_or_retry(msg, false);
        }
        tr.action = (config_.fits_locally && serving_locally_)
                        ? PairActionKind::serve_local_only
                        : PairActionKind::return_503;
        tr.http_status = active_http;
        return tr;

    case PairState::verifying_identity:
        if (event.kind == PairEvent::Kind::identity_received) {
            if (!event.identity.has_value()) {
                return local_or_retry("identity verification aborted: missing peer identity payload",
                                      true);
            }
            const std::string mismatch = verify_identity(config_, *event.identity);
            if (!mismatch.empty()) {
                return local_or_retry("identity verification aborted: " + mismatch, true);
            }
            state_ = PairState::healthy;
            serving_locally_ = false;
            retry_count_ = 0;
            current_backoff_ms_ = 0;
            next_retry_at_ms_ = 0;
            phase_deadline_ms_ = 0;
            tr.to = state_;
            tr.action = PairActionKind::serve_sharded;
            tr.http_status = 200;
            tr.attempt = 0;
            tr.backoff_ms = 0;
            tr.next_retry_at_ms = 0;
            tr.reason = "peer identity verified; restored Healthy sharded state";
            return tr;
        }
        if (event.kind == PairEvent::Kind::peer_lost ||
            event.kind == PairEvent::Kind::reconnect_transport_failed) {
            const std::string msg = event.reason.empty()
                                        ? "peer lost during identity verification"
                                        : event.reason;
            return local_or_retry(msg, false);
        }
        if (event.kind == PairEvent::Kind::tick && config_.verify_timeout_ms > 0 &&
            event.now_ms >= phase_deadline_ms_) {
            const std::string msg = event.reason.empty()
                                        ? "identity verification timed out"
                                        : event.reason;
            return local_or_retry(msg, false);
        }
        tr.action = (config_.fits_locally && serving_locally_)
                        ? PairActionKind::serve_local_only
                        : PairActionKind::return_503;
        tr.http_status = active_http;
        return tr;

    case PairState::failed:
        tr.action = PairActionKind::return_503;
        tr.http_status = 503;
        tr.reason = "pair recovery failed; manual reset required";
        return tr;
    }

    return tr;
}

} // namespace strix::deploy
