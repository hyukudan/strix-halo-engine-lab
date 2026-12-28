#include "strix/tier/io_arbiter.hpp"
#include <algorithm>
#include <stdexcept>

namespace strix::tier {
IoArbiter::IoArbiter(std::size_t queue_depth, std::uint64_t byte_credit)
    : depth_(queue_depth), limit_(byte_credit), available_(byte_credit) {
    if (!depth_ || !available_) throw std::invalid_argument("empty I/O budget");
}

void IoArbiter::enqueue(IoRequest request) {
    if (!request.bytes || request.bytes > limit_) throw std::invalid_argument("invalid I/O credit request");
    const auto same = [&](const IoRequest &job) { return job.id == request.id; };
    if (std::ranges::any_of(active_, same) || std::ranges::any_of(pending_, same))
        throw std::invalid_argument("duplicate I/O id");
    pending_.push_back(request);
}

std::optional<IoRequest> IoArbiter::dispatch(bool arena_backpressure) {
    if (active_.size() == depth_ || pending_.empty()) return {};
    // Promote KV archival alongside P1, preserving FIFO ties and demand precedence.
    const auto rank = [&](const IoRequest &job) {
        if (arena_backpressure && job.stream == IoStream::KV && job.priority == IoPriority::P3) return IoPriority::P1;
        return job.priority;
    };
    auto next = std::ranges::min_element(pending_, {}, rank);
    // Reserve capacity for the oldest highest-priority job to avoid starvation.
    if (next->bytes > available_) return {};
    available_ -= next->bytes;
    active_.splice(active_.end(), pending_, next);
    return *next;
}

void IoArbiter::complete(std::uint64_t id) {
    auto job = std::ranges::find(active_, id, &IoRequest::id);
    if (job == active_.end()) throw std::invalid_argument("unknown active I/O id");
    available_ += job->bytes;
    active_.erase(job);
}
} // namespace strix::tier
