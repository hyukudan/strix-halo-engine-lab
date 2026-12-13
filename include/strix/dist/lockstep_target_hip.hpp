#pragma once
#include "strix/dist/lockstep_execution_hip.hpp"
#include "strix/dist/lockstep_head_hip.hpp"
#include "strix/dist/lockstep_options.hpp"
#include "strix/pair/handshake.hpp"
#include <iosfwd>

namespace strix::dist::lockstep {
// A routed BF16 target with strided token rows, a native expert union and
// an application-supplied greedy projector. A zero column budget leaves TP off.
struct TargetGeometry {
    unsigned width, top_k, experts, max_rows, vocabulary;
    WireMode mode;
    std::size_t column_bytes;
    bool output_sum = false, output_columns = false;
    [[nodiscard]] std::size_t capacity() const;
};

class LockstepTarget {
public:
    LockstepTarget(LockstepLink& link, TargetGeometry geometry, LockstepHead::Greedy project, bool replay);
    ~LockstepTarget();
    [[nodiscard]] Execution& binding() noexcept;
    void clear() noexcept;
    [[nodiscard]] unsigned divergence_traps() const;
    [[nodiscard]] unsigned captures() const noexcept;
    [[nodiscard]] std::uint64_t launches() const noexcept;
private:
    struct State;
    std::unique_ptr<State> state_;
};
// The session retains one queue and owns the wire cursor across target and
// block proposal. Supplied stream, weight storage and checkpoints stay live
// until the session drains and its graph caches have been destroyed.
class TargetSession {
public:
    TargetSession(OpenedTransport opened, const Options& options, pair::PairHello hello,
                  TargetGeometry geometry, hipStream_t stream, LockstepHead::Greedy project, bool parallel);
    ~TargetSession();
    [[nodiscard]] Execution& binding() noexcept;
    [[nodiscard]] LockstepDraft* draft() noexcept;
    [[nodiscard]] LockstepSelector* selector() noexcept;
    void agree(std::span<const std::byte> bytes, std::string_view name);
    void finish(std::ostream& receipt);
private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace strix::dist::lockstep
