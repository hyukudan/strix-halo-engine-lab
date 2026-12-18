#include "strix/dist/cooperative_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strix::dist::coop {
namespace {
static_assert(sizeof(Request) == 16);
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
    if (output.empty() || output.size() > rows_) throw std::invalid_argument("cooperative output rows");
    const auto rows = static_cast<unsigned>(output.size());
    const Slice full{0, vocabulary_}, left{0, vocabulary_ / 2U};
    Window own{}, other{};
    auto a = std::span(own).first(rows);
    auto b = std::span(other).first(rows);
    Route route = Route::local;
    if (link_ && availability == Peer::idle) {
        const Request job{sequence_ + 1U, rows, vocabulary_};
        std::memcpy(frame_.data(), &job, prefix);
        local.enqueue(left);
        ++sequence_; // advance only once the local leg is in flight
        try {
            // GPU runs the local half while the calling thread drives both legs.
            link_->send(frame_.first(prefix));
            link_->send(hidden().first(hidden().size() / rows_ * rows));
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
            for (unsigned r = 0; r < rows; ++r)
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
    finish_window(vocabulary_, sequence_, a, route == Route::split ? b : b.first(0), output);
    return route;
}

void finish_window(unsigned vocabulary, std::uint64_t sequence, std::span<Candidate> a,
                   std::span<const Candidate> b, std::span<Candidate> output) {
    if (a.size() != output.size() || (!b.empty() && b.size() != a.size()))
        throw std::invalid_argument("cooperative merge shape");
    const Slice full{0, vocabulary}, left{0, vocabulary / 2U}, right{left.count, vocabulary - left.count};
    for (unsigned r = 0; r < a.size(); ++r) {
        validate(a[r], b.empty() ? full : left);
        if (!b.empty()) {
            if (b[r].ticket != sequence * max_rows + r) throw std::runtime_error("stale cooperative candidate");
            validate(b[r], right);
            if (pair::argmax_take_peer(a[r].value, a[r].id, b[r].value, b[r].id)) a[r] = b[r];
        }
        a[r].ticket = sequence * max_rows + r;
    }
    std::copy(a.begin(), a.end(), output.begin());
}

void Head::stop() {
    if (!link_) return;
    const Request job{++sequence_, 0, vocabulary_};
    std::fill(hidden().begin(), hidden().end(), std::byte{});
    std::memcpy(frame_.data(), &job, prefix);
    link_->send(frame_.first(prefix));
    link_ = nullptr;
}

bool Head::assist(const std::function<bool(std::span<const std::byte>)>& stage, const Projection& remote) {
    if (!link_) throw std::logic_error("cooperative helper without link");
    link_->receive(frame_.first(prefix));
    Request job{};
    std::memcpy(&job, frame_.data(), prefix);
    if (job.sequence != ++sequence_ || job.vocabulary != vocabulary_ || job.rows > rows_)
        throw std::runtime_error("cooperative job mismatch");
    if (!job.rows) { link_ = nullptr; return false; }
    const auto rows = job.rows;
    auto payload = hidden().first(hidden().size() / rows_ * rows);
    link_->receive(payload);
    Window result{};
    auto picks = std::span(result).first(rows);
    if (stage(payload)) {
        const auto cut = vocabulary_ / 2U;
        remote.enqueue({cut, vocabulary_ - cut});
        remote.finish(picks);
    } else {
        for (auto& pick : picks) pick.id = busy_id;
    }
    for (unsigned r = 0; r < rows; ++r) picks[r].ticket = sequence_ * max_rows + r;
    link_->send(std::as_bytes(picks));
    return true;
}
} // namespace strix::dist::coop
