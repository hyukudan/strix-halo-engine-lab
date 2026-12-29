#pragma once

#include "strix/dist/stream_socket.hpp"
#include "strix/models/magi2/magi2_strix_sharding.hpp"

#include <algorithm>
#include <stop_token>
#include <vector>

namespace strix::magi2::sharding {

// Explicit opt-in for qualification only. Rounded branch sums are NOT EXACT
// relative to the unpartitioned projection, even with bit-perfect delivery.
enum class QualityGate { unset, evaluate_bf16_partials_v1 };

// One connected StreamListener::accept / stream_connect endpoint per request.
// Single scheduler owner. Only the stop callback runs concurrently.
class Ep2Transport {
    dist::StreamSocket socket_;
    unsigned rank_;
    exec::DistributedCohortScheduler scheduler_{1};
    std::stop_token stop_;
    struct Interrupt {
        dist::StreamSocket& socket;
        void operator()() const noexcept { socket.shutdown(); }
    };
    std::stop_callback<Interrupt> interrupt_;
    std::vector<std::uint16_t> peer_;

    void check() {
        if (scheduler_.aborted() || stop_.stop_requested())
            throw dist::StreamError("MAGI-2 EP2 cancelled");
    }
    void send(const void* data, std::size_t n) {
        const std::span part(static_cast<const std::uint8_t*>(data), n);
        socket_.write_gather({&part, 1});
    }
    void receive(void* data, std::size_t n) {
        socket_.read_all(static_cast<std::uint8_t*>(data), n);
    }
    void header(PacketHeader h) {
        check();
        send(&h, sizeof h);
        h.rank = 1 - rank_;
        PacketHeader incoming;
        receive(&incoming, sizeof incoming);
        if (!accept_header(scheduler_, h, incoming))
            throw dist::StreamError("MAGI-2 EP2 header mismatch");
    }

public:
    Ep2Transport(std::intptr_t fd, unsigned rank, std::chrono::milliseconds timeout,
                 QualityGate gate, std::stop_token stop = {})
        : socket_(fd, timeout, {.label = "MAGI-2 EP2"}), rank_(rank),
          stop_(stop), interrupt_(stop, Interrupt{socket_}) {
        if (rank > 1 || timeout.count() <= 0 || gate != QualityGate::evaluate_bf16_partials_v1)
            throw std::invalid_argument("EP2 needs rank 0/1, positive timeout and BF16 quality gate");
    }
    unsigned rank() const noexcept { return rank_; }
    void abort() noexcept {
        scheduler_.abort();
        socket_.shutdown();
    }

    // Both sides derive lengths locally (including a fixed-size shape frame).
    void broadcast(std::uint32_t chunk, std::span<std::uint8_t> bytes) try {
        header({.phase = Phase::streams, .chunk = chunk, .rank = rank_, .payload_bytes = bytes.size()});
        if (!bytes.empty()) {
            if (rank_) receive(bytes.data(), bytes.size());
            else send(bytes.data(), bytes.size());
        }
        check();
    } catch (...) { abort(); throw; }

    void reduce(std::uint32_t step, std::uint32_t layer, Phase phase,
                std::span<std::uint16_t> local, std::uint32_t chunk = 0) try {
        if ((phase != Phase::attention && phase != Phase::ffn) || local.empty())
            throw std::invalid_argument("invalid EP2 reduction");
        header({.phase = phase, .step = step, .layer = layer, .chunk = chunk,
                .rank = rank_, .payload_bytes = local.size_bytes()});
        peer_.resize(local.size());
        // Complementary order even when the tensor exceeds both socket buffers.
        if (!rank_) send(local.data(), local.size_bytes());
        receive(peer_.data(), local.size_bytes());
        if (rank_) send(local.data(), local.size_bytes());
        check();
        if (rank_) {
            combine_partials(peer_, local); // deterministic rank order
            std::copy(peer_.begin(), peer_.end(), local.begin());
        } else combine_partials(local, peer_);
    } catch (...) { abort(); throw; }
};

} // namespace strix::magi2::sharding
