#include "strix/engram/read_ahead.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace strix::engram {

ReadAhead::ReadAhead(RowReader& reader) : reader_(reader), prefetcher_(kQueueDepth) {}

ReadAhead::~ReadAhead() {
    prefetcher_.wait_idle_noexcept();
    prefetcher_.stop();
}

std::uint64_t ReadAhead::submit(std::vector<RowRequest> requests) {
    std::uint64_t ticket = 0;
    std::uint32_t row_count = 0;
    bool empty = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ticket = next_ticket_++;
        auto [it, inserted] = blocks_.try_emplace(ticket);
        if (!inserted) throw std::overflow_error("Engram read-ahead: ticket already in use");
        Block& b = it->second;
        b.requests = std::move(requests);
        empty = b.requests.empty();
        row_count = static_cast<std::uint32_t>(
            std::min<std::size_t>(b.requests.size(), std::numeric_limits<std::uint32_t>::max()));
        if (empty) b.done = true;
    }
    if (!empty) {
        const PrefetchKey key{
            .layer = static_cast<std::uint32_t>(ticket & 0xFFFFFFFFULL),
            .pos0 = 0U,
            .rows = row_count,
            .speculative = false,
            .tag = ticket,
        };
        try {
            (void)prefetcher_.prefetch(key, [this, ticket](const PrefetchKey&) { run_block(ticket); });
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            blocks_.erase(ticket);
            throw;
        }
    }
    return ticket;
}

void ReadAhead::run_block(std::uint64_t ticket) {
    std::span<const RowRequest> requests;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Block& b = blocks_.at(ticket);  // map nodes are stable; a queued block is never released before done
        requests = b.requests;
    }
    std::vector<std::uint8_t> bytes;
    std::exception_ptr error;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        bytes.resize(requests.size() * reader_.row_bytes());
        reader_.read(requests, bytes);
    } catch (...) {
        error = std::current_exception();
        bytes.clear();
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Block& b = blocks_.at(ticket);
        b.bytes = std::move(bytes);
        b.error = error;
        b.done = true;
        ++stats_.blocks;
        stats_.rows += requests.size();
        stats_.read_seconds += seconds;
    }
    done_.notify_all();
}

std::span<const std::uint8_t> ReadAhead::wait(std::uint64_t ticket) {
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    const auto it = blocks_.find(ticket);
    if (it == blocks_.end()) throw std::out_of_range("Engram read-ahead: unknown or released ticket");
    Block& b = it->second;
    done_.wait(lock, [&b] { return b.done; });
    stats_.wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (b.error) std::rethrow_exception(b.error);
    return b.bytes;
}

void ReadAhead::release(std::uint64_t ticket) {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto it = blocks_.find(ticket);
    if (it == blocks_.end()) return;
    done_.wait(lock, [&it] { return it->second.done; });  // the worker may still be writing it
    blocks_.erase(it);
}

std::size_t ReadAhead::held() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return blocks_.size();
}

ReadAheadStats ReadAhead::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

AsyncPrefetcherStats ReadAhead::prefetcher_stats() const noexcept {
    return prefetcher_.stats();
}

WindowReadAhead::WindowReadAhead(ReadAhead& reader, std::span<const std::uint32_t> layers,
                                 std::uint32_t first, std::uint32_t last, bool stagger)
    : reader_(reader), tickets_(layers.size()) {
    for (std::size_t i = 0; i < layers.size(); ++i)
        if (layers[i] >= first && layers[i] < last) ordinals_.push_back(i);
    if (stagger) {
        std::stable_sort(ordinals_.begin(), ordinals_.end(), [&](auto a, auto b) { return layers[a] < layers[b]; });
        ordinals_.erase(std::unique(ordinals_.begin(), ordinals_.end(), [&](auto a, auto b) {
            return layers[a] == layers[b];
        }), ordinals_.end());
    }
}

WindowReadAhead::~WindowReadAhead() {
    for (std::size_t i = 0; i < next_; ++i) reader_.release(*tickets_[ordinals_[i]]);
}

std::span<const std::uint8_t> WindowReadAhead::wait(std::size_t ordinal) {
    const auto ticket = tickets_.at(ordinal);
    if (!ticket) throw std::logic_error("Engram read-ahead: layer was not scheduled");
    return reader_.wait(*ticket);
}

} // namespace strix::engram
