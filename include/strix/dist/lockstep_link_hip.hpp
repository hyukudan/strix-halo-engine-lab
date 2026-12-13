#pragma once
#include <hip/hip_runtime.h>
#include "strix/dist/open_transport.hpp"
#include "strix/dist/lockstep_schedule.hpp"
#include <functional>
#include <memory>
#include <span>
#include <string_view>

namespace strix::dist::lockstep {
// Counts reflect issued messages, including graph launches. Recording has no
// side effects on the live cursor. `direct` counts the messages the schedule
// puts on the Direct rings.
struct Traffic {
    std::uint64_t exchanges = 0, experts = 0, heads = 0, drafts = 0, joins = 0, trunk = 0, direct = 0;
    void add(const Traffic& other) noexcept;
};
enum class Payload { other, experts, head, draft, join, trunk };

struct Ticket {
    std::uint64_t number;
    const std::uint64_t* base;
};

// One stream owns both the producer and consumer of each exchange.
class LockstepLink {
public:
    LockstepLink(OpenedTransport opened, unsigned rank, std::size_t capacity, hipStream_t stream);
    ~LockstepLink();
    // Only hint an immediately adjacent Direct payload in this pass.
    // Schedule::next_direct returns zero at route and pass boundaries.
    // Independent launches may use the same stream between the producer and
    // consumer. They must touch neither the wire buffers nor the link.
    void exchange(hipStream_t stream, const void* tx, void* rx, std::size_t bytes,
                  std::size_t next_hint, Tag tag, Payload payload = Payload::other,
                  const std::function<void()>& independent = {});
    void exchange_host(std::span<const std::byte> out, std::span<std::byte> in);
    void agree(std::span<const std::byte> local, std::string_view what);
    // Both peers call this outside capture. Zero disables the control
    // worker. A nonzero interval applies only to direct replay epochs.
    void configure_pulse(unsigned interval_us);
    [[nodiscard]] std::uint64_t pulses() const noexcept;
    void check() const;
    void quiesce(hipStream_t stream);
    [[nodiscard]] std::uint64_t exchanges() const noexcept { return traffic_.exchanges; }
    [[nodiscard]] std::uint64_t direct_exchanges() const noexcept { return traffic_.direct; }
    [[nodiscard]] const Traffic& traffic() const noexcept { return traffic_; }
    [[nodiscard]] const Schedule& schedule() const noexcept;
    [[nodiscard]] Ticket ticket(std::uint64_t eager) const;
    [[nodiscard]] DeviceExchangeStats direct_stats() const;
    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] hipStream_t stream() const noexcept;
    [[nodiscard]] std::uint64_t prepost_misses() const { return direct_stats().prepost_misses; }
    [[nodiscard]] Transport& transport();
    [[nodiscard]] unsigned rank() const noexcept { return rank_; }
private:
    friend class LockstepGraph;
    struct State;
    std::unique_ptr<State> state_;
    unsigned rank_;
    Traffic traffic_;
    std::uint64_t controls_ = 0;
};

// One cache per fixed binding. The owner stages variable inputs on its stream
// before run(), and changes the program key or clears the cache whenever an
// address or launch policy changes. A refusal is terminal for a symmetric
// round: the peer may already have launched. No implicit one-sided fallback.
// A recorded round uses one route: a link whose schedule splits messages
// between Channel and the Direct rings is refused at construction.
class LockstepGraph {
public:
    using Work = std::function<void()>;
    explicit LockstepGraph(LockstepLink& link, bool allow_events = false);
    ~LockstepGraph();
    void run(std::uint64_t program, unsigned rows, std::size_t messages, const Work& work);
    void clear() noexcept;
    [[nodiscard]] unsigned captures() const noexcept;
    [[nodiscard]] std::uint64_t launches() const noexcept;
    [[nodiscard]] bool recording() const noexcept;
private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace strix::dist::lockstep
