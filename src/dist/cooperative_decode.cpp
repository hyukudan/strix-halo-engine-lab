#include "strix/dist/cooperative_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strix::dist::coop {
namespace {
struct Request {
    std::uint64_t sequence;
    std::uint32_t rows, vocabulary;
};
static_assert(sizeof(Request) == Head::prefix);
constexpr auto busy_id = pair::kNonFiniteId - 1U;

void validate(const Candidate& pick, Slice slice) {
    if (pick.id == pair::kNonFiniteId || !std::isfinite(pick.value))
        throw std::runtime_error("non-finite cooperative head");
    if (pick.id < slice.first || pick.id - slice.first >= slice.count)
        throw std::runtime_error("cooperative head id outside slice");
}
} // namespace

Head::Head(Transport* link, unsigned vocabulary, unsigned rows, std::span<std::byte> frame)
    : link_(link), vocabulary_(vocabulary), rows_(rows), frame_(frame) {
    if (rows == 0 || rows > max_rows || vocabulary < 2 || vocabulary > busy_id ||
        frame.size() <= prefix || hidden().size() % rows != 0 || (link && !link->verifies_delivery()))
        throw std::invalid_argument("invalid cooperative head shape or unchecked link");
}

Route Head::select(Peer availability, const Projection& local, std::span<Candidate> output) {
    if (output.size() != rows_) throw std::invalid_argument("cooperative output rows");
    const Slice full{0, vocabulary_}, left{0, vocabulary_ / 2U}, right{left.count, vocabulary_ - left.count};
    Window own{}, other{};
    auto a = std::span(own).first(rows_);
    auto b = std::span(other).first(rows_);
    Route route = Route::local;
    if (link_ && availability == Peer::idle) {
        const Request job{sequence_ + 1U, rows_, vocabulary_};
        std::memcpy(frame_.data(), &job, prefix);
        local.enqueue(left);
        ++sequence_; // advance only once the local leg is in flight
        try {
            // GPU runs the local half while the calling thread drives both legs.
            link_->send(frame_);
            link_->receive(std::as_writable_bytes(b));
            route = Route::split;
        } catch (const std::exception&) {
            // Never reuse an ambiguous sequence or consume a partial reply.
            auto* lost = link_;
            link_ = nullptr;
            try { lost->abort("cooperative head link lost"); } catch (...) {}
            route = Route::lost;
        }
        local.finish(a);
        if (route == Route::split) {
            for (unsigned r = 0; r < rows_; ++r)
                if (b[r].ticket != sequence_ * max_rows + r) {
                    // The link is out of step; never reuse it.
                    auto* lost = link_;
                    link_ = nullptr;
                    try { lost->abort("stale cooperative head reply"); } catch (...) {}
                    throw std::runtime_error("stale cooperative head reply");
                }
            if (std::all_of(b.begin(), b.end(), [](Candidate c) { return c.id == busy_id; }))
                route = Route::declined;
        }
    }
    if (route != Route::split) {
        local.enqueue(full);
        local.finish(a);
    }
    for (unsigned r = 0; r < rows_; ++r) {
        validate(a[r], route == Route::split ? left : full);
        if (route == Route::split) {
            validate(b[r], right);
            if (pair::argmax_take_peer(a[r].value, a[r].id, b[r].value, b[r].id)) a[r] = b[r];
        }
        a[r].ticket = sequence_ * max_rows + r;
    }
    std::copy(a.begin(), a.end(), output.begin());
    return route;
}

void Head::stop() {
    if (!link_) return;
    const Request job{++sequence_, 0, vocabulary_};
    std::fill(hidden().begin(), hidden().end(), std::byte{});
    std::memcpy(frame_.data(), &job, prefix);
    link_->send(frame_);
    link_ = nullptr;
}

bool Head::assist(const std::function<bool(std::span<const std::byte>)>& stage, const Projection& remote) {
    if (!link_) throw std::logic_error("cooperative helper without link");
    link_->receive(frame_);
    Request job{};
    std::memcpy(&job, frame_.data(), prefix);
    if (job.sequence != ++sequence_ || job.vocabulary != vocabulary_ || (job.rows && job.rows != rows_))
        throw std::runtime_error("cooperative job mismatch");
    if (!job.rows) { link_ = nullptr; return false; }
    Window result{};
    auto picks = std::span(result).first(rows_);
    if (stage(hidden())) {
        const auto cut = vocabulary_ / 2U;
        remote.enqueue({cut, vocabulary_ - cut});
        remote.finish(picks);
    } else {
        for (auto& pick : picks) pick.id = busy_id;
    }
    for (unsigned r = 0; r < rows_; ++r) picks[r].ticket = sequence_ * max_rows + r;
    link_->send(std::as_bytes(picks));
    return true;
}
} // namespace strix::dist::coop
