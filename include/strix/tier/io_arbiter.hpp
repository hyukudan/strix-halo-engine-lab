#pragma once
#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>

namespace strix::tier {
enum class IoStream { TierStream, Engram, KV };
enum class IoPriority { P0, P1, P2, P3 }; // demand, verify/cohort, lookahead, archival
struct IoRequest {
    std::uint64_t id;
    IoStream stream;
    IoPriority priority;
    std::uint64_t bytes;
};

// One scheduler owns the shared in-flight credits. Return credits only
// after transport completion, including cancelled and failed transfers.
class IoArbiter {
  public:
    IoArbiter(std::size_t queue_depth, std::uint64_t byte_credit);
    void enqueue(IoRequest);
    std::optional<IoRequest> dispatch(bool arena_backpressure = false);
    void complete(std::uint64_t id);

  private:
    std::size_t depth_;
    std::uint64_t limit_, available_;
    std::list<IoRequest> pending_, active_;
};
} // namespace strix::tier
