#pragma once

#include "strix/dist/transport.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::test {

// In-memory two-rank transport: whole messages, in order, per direction.
struct Wire {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::byte>> q[2];  // q[r]: messages waiting for rank r
    bool aborted = false;
    std::string why;
};

class QueueTransport final : public strix::dist::Transport {
public:
    QueueTransport(std::shared_ptr<Wire> wire, int rank) : wire_(std::move(wire)), rank_(rank) {}
    void send(std::span<const std::byte> message) override {
        std::vector<std::byte> copy(message.begin(), message.end());
        if (tamper) tamper(copy, sent_);
        ++sent_;
        std::lock_guard lock(wire_->m);
        if (wire_->aborted) throw std::runtime_error("link aborted: " + wire_->why);
        wire_->q[1 - rank_].push_back(std::move(copy));
        wire_->cv.notify_all();
    }
    void receive(std::span<std::byte> message) override {
        std::unique_lock lock(wire_->m);
        if (!wire_->cv.wait_for(lock, deadline, [&] { return wire_->aborted || !wire_->q[rank_].empty(); }))
            throw std::runtime_error("test transport deadline");
        if (wire_->q[rank_].empty()) throw std::runtime_error("link aborted: " + wire_->why);
        auto got = std::move(wire_->q[rank_].front());
        wire_->q[rank_].pop_front();
        if (got.size() != message.size()) throw std::runtime_error("message size mismatch");
        std::memcpy(message.data(), got.data(), got.size());
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        send(out);
        receive(in);
    }
    std::chrono::milliseconds deadline{30000};
    std::chrono::milliseconds control_timeout() const noexcept override { return deadline; }
    std::string name() const override { return "test-queue"; }
    bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string& why) override {
        std::lock_guard lock(wire_->m);
        if (!wire_->aborted) wire_->why = why;
        wire_->aborted = true;
        wire_->cv.notify_all();
    }
    std::function<void(std::vector<std::byte>&, std::uint64_t)> tamper;  // (message, index of this rank's send)

private:
    std::shared_ptr<Wire> wire_;
    int rank_;
    std::uint64_t sent_ = 0;
};

struct Pair {
    std::shared_ptr<Wire> wire = std::make_shared<Wire>();
    QueueTransport t0{wire, 0}, t1{wire, 1};
};

}  // namespace strix::test
