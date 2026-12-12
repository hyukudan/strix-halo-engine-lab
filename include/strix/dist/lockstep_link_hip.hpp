#pragma once
#include <hip/hip_runtime.h>
#include "strix/dist/open_transport.hpp"
#include "strix/dist/lockstep_schedule.hpp"
#include <memory>
#include <span>

namespace strix::dist::lockstep {
// One stream owns both the producer and consumer of each exchange.
class LockstepLink {
public:
    LockstepLink(OpenedTransport opened, unsigned rank, std::size_t capacity, hipStream_t stream);
    ~LockstepLink();
    // Only hint an immediately adjacent Direct payload in this pass.
    // Schedule::next_direct returns zero at route and pass boundaries.
    void exchange(hipStream_t stream, const void* tx, void* rx, std::size_t bytes,
                  std::size_t next_hint, Tag tag);
    void exchange_host(std::span<const std::byte> out, std::span<std::byte> in);
    void check() const;
    void quiesce(hipStream_t stream);
    [[nodiscard]] std::uint64_t exchanges() const noexcept { return exchanges_; }
    [[nodiscard]] std::uint64_t direct_exchanges() const noexcept { return direct_exchanges_; }
    [[nodiscard]] const Schedule& schedule() const noexcept;
    [[nodiscard]] DeviceExchangeStats direct_stats() const;
    [[nodiscard]] std::uint64_t prepost_misses() const { return direct_stats().prepost_misses; }
    [[nodiscard]] Transport& transport();
    [[nodiscard]] unsigned rank() const noexcept { return rank_; }
private:
    struct State;
    std::unique_ptr<State> state_;
    unsigned rank_;
    std::uint64_t exchanges_ = 0, direct_exchanges_ = 0, controls_ = 0;
};
} // namespace strix::dist::lockstep
