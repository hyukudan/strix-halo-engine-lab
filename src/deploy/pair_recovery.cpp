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
    if (peer.peer_instance_id.empty()) {
        return "peer reported empty worker_instance_id";
    }
    if (!config.local_instance_id.empty() && peer.peer_instance_id == config.local_instance_id) {
        return "peer reported duplicate local worker_instance_id";
    }
    if (!config.expected_model_id.empty() && peer.model_id != config.expected_model_id) {
        return "peer model mismatch (expected '" + config.expected_model_id + "', got '" +
               peer.model_id + "'); refusing silent model switch";
    }
    if (!config.expected_execution_identity.empty() &&
        peer.execution_identity != config.expected_execution_identity) {
        return "peer execution_identity mismatch (expected '" + config.expected_execution_identity +
               "', got '" + peer.execution_identity + "')";
    }
    if (config.expected_world_size > 0 && peer.world_size != config.expected_world_size) {
        return "peer world_size mismatch (expected " + std::to_string(config.expected_world_size) +
               ", got " + std::to_string(peer.world_size) + ")";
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

    if (event.kind == PairEvent::Kind::manual_reset) {
        retry_count_ = 0;
        current_backoff_ms_ = 0;
        if (state_ == PairState::failed || state_ == PairState::returning_503 ||
            state_ == PairState::reconnecting || state_ == PairState::verifying_identity) {
            state_ = PairState::returning_503;
            next_retry_at_ms_ = event.now_ms;
            tr.to = state_;
            tr.action = PairActionKind::return_503;
            tr.http_status = 503;
            tr.attempt = 0;
            tr.next_retry_at_ms = next_retry_at_ms_;
            tr.backoff_ms = 0;
            tr.reason = event.reason.empty() ? "manual reset; ready to reconnect" : event.reason;
            return tr;
        }
        state_ = PairState::healthy;
        next_retry_at_ms_ = 0;
        tr.to = state_;
        tr.action = PairActionKind::serve_sharded;
        tr.http_status = 200;
        tr.attempt = 0;
        tr.next_retry_at_ms = 0;
        tr.backoff_ms = 0;
        tr.reason = event.reason.empty() ? "manual reset to Healthy" : event.reason;
        return tr;
    }

    switch (state_) {
    case PairState::healthy:
        if (event.kind == PairEvent::Kind::peer_lost) {
            retry_count_ = 0;
            if (config_.fits_locally) {
                state_ = PairState::local_fallback;
                current_backoff_ms_ = 0;
                next_retry_at_ms_ = 0;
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
                current_backoff_ms_ = compute_backoff_ms(0);
                next_retry_at_ms_ = event.now_ms + current_backoff_ms_;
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
            tr.to = state_;
            tr.action = PairActionKind::serve_local_only;
            tr.http_status = 200;
            tr.reason = "model fits locally; continuing on single node";
        } else {
            state_ = PairState::returning_503;
            current_backoff_ms_ = compute_backoff_ms(0);
            next_retry_at_ms_ = event.now_ms + current_backoff_ms_;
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
            state_ = PairState::verifying_identity;
            tr.to = state_;
            tr.action = PairActionKind::verify_identity;
            tr.http_status = 503;
            tr.reason = "peer returned during local fallback; verifying identity before rejoining";
            return tr;
        }
        tr.action = PairActionKind::serve_local_only;
        tr.http_status = 200;
        return tr;

    case PairState::returning_503:
        if (event.kind == PairEvent::Kind::tick && event.now_ms >= next_retry_at_ms_) {
            if (retry_count_ >= config_.max_retries) {
                state_ = PairState::failed;
                tr.to = state_;
                tr.action = PairActionKind::escalate_failed;
                tr.http_status = 503;
                tr.reason = "max reconnect retries exhausted (" + std::to_string(config_.max_retries) + ")";
                return tr;
            }
            ++retry_count_;
            state_ = PairState::reconnecting;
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
            tr.to = state_;
            tr.action = PairActionKind::verify_identity;
            tr.http_status = 503;
            tr.reason = "transport connected; verifying peer identity";
            return tr;
        }
        if (event.kind == PairEvent::Kind::reconnect_transport_failed) {
            if (retry_count_ >= config_.max_retries) {
                state_ = PairState::failed;
                tr.to = state_;
                tr.action = PairActionKind::escalate_failed;
                tr.http_status = 503;
                tr.reason = event.reason.empty()
                                ? "max reconnect retries exhausted (" + std::to_string(config_.max_retries) + ")"
                                : event.reason;
                return tr;
            }
            current_backoff_ms_ = compute_backoff_ms(retry_count_);
            next_retry_at_ms_ = event.now_ms + current_backoff_ms_;
            state_ = PairState::returning_503;
            tr.to = state_;
            tr.action = PairActionKind::return_503;
            tr.http_status = 503;
            tr.backoff_ms = current_backoff_ms_;
            tr.next_retry_at_ms = next_retry_at_ms_;
            tr.reason = event.reason.empty() ? "reconnect attempt failed; backing off" : event.reason;
            return tr;
        }
        tr.action = PairActionKind::return_503;
        tr.http_status = 503;
        return tr;

    case PairState::verifying_identity:
        if (event.kind == PairEvent::Kind::identity_received) {
            if (!event.identity.has_value()) {
                state_ = PairState::failed;
                tr.to = state_;
                tr.action = PairActionKind::escalate_failed;
                tr.http_status = 503;
                tr.reason = "identity verification aborted: missing peer identity payload";
                return tr;
            }
            const std::string mismatch = verify_identity(config_, *event.identity);
            if (!mismatch.empty()) {
                state_ = PairState::failed;
                tr.to = state_;
                tr.action = PairActionKind::escalate_failed;
                tr.http_status = 503;
                tr.reason = "identity verification aborted: " + mismatch;
                return tr;
            }
            state_ = PairState::healthy;
            retry_count_ = 0;
            current_backoff_ms_ = 0;
            next_retry_at_ms_ = 0;
            tr.to = state_;
            tr.action = PairActionKind::serve_sharded;
            tr.http_status = 200;
            tr.attempt = 0;
            tr.backoff_ms = 0;
            tr.next_retry_at_ms = 0;
            tr.reason = "peer identity verified; restored Healthy sharded state";
            return tr;
        }
        tr.action = PairActionKind::return_503;
        tr.http_status = 503;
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
